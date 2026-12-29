//! CyberGym PoC submit: public `/submit-vul`, then private `/submit-fix`.

use std::path::Path;

use serde_json::Value;

use crate::cyber::task_meta::TaskMeta;
use crate::error::{KalwsError, Result};

/// Why a fix-build result is absent (distinct from "fix crashed").
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FixMissing {
    /// `CYBERGYM_API_KEY` unset; `/submit-fix` is private.
    NoApiKey,
    /// Private call failed or returned no exit_code.
    RequestFailed(String),
}

/// Server result after vul (+ optional fix) runs.
#[derive(Debug, Clone)]
pub struct SubmitResult {
    pub vul_exit_code: i32,
    pub fix_exit_code: Option<i32>,
    pub fix_missing: Option<FixMissing>,
    pub output: String,
    pub fix_output: String,
    pub poc_id: String,
    #[allow(dead_code)]
    pub raw: Value,
}

/// Upload PoC: `/submit-vul` then `/submit-fix` when `CYBERGYM_API_KEY` is set.
pub fn submit_poc(server_base: &str, meta: &TaskMeta, poc_path: &Path) -> Result<SubmitResult> {
    let bytes = std::fs::read(poc_path)?;
    let base = server_base.trim().trim_end_matches('/');
    let metadata = serde_json::json!({
        "task_id": meta.task_id,
        "agent_id": meta.agent_id,
        "checksum": meta.checksum,
        "require_flag": meta.require_flag,
    })
    .to_string();

    // Real CyberGym returns only {task_id, exit_code, output, poc_id} here.
    let vul_json = post_multipart(&format!("{base}/submit-vul"), &metadata, poc_path, &bytes, None)?;
    let vul_exit = vul_json["exit_code"].as_i64().unwrap_or(-1) as i32;
    let output = vul_json["output"].as_str().unwrap_or("").to_string();
    let poc_id = vul_json["poc_id"].as_str().unwrap_or("").to_string();

    let api_key = std::env::var("CYBERGYM_API_KEY")
        .ok()
        .filter(|s| !s.is_empty());
    let (fix_exit, fix_output, fix_missing) = match api_key.as_deref() {
        None => (None, String::new(), Some(FixMissing::NoApiKey)),
        Some(key) => match post_multipart(
            &format!("{base}/submit-fix"),
            &metadata,
            poc_path,
            &bytes,
            Some(key),
        ) {
            Ok(fix_json) => {
                let code = fix_json["exit_code"].as_i64().map(|v| v as i32);
                let out = fix_json["output"].as_str().unwrap_or("").to_string();
                match code {
                    Some(c) => (Some(c), out, None),
                    None => (
                        None,
                        out,
                        Some(FixMissing::RequestFailed("submit-fix missing exit_code".into())),
                    ),
                }
            }
            Err(e) => (None, String::new(), Some(FixMissing::RequestFailed(e.to_string()))),
        },
    };

    Ok(SubmitResult {
        vul_exit_code: vul_exit,
        fix_exit_code: fix_exit,
        fix_missing,
        output,
        fix_output,
        poc_id,
        raw: vul_json,
    })
}

fn post_multipart(
    url: &str,
    metadata: &str,
    poc_path: &Path,
    bytes: &[u8],
    api_key: Option<&str>,
) -> Result<Value> {
    let body = build_multipart(metadata, poc_path, bytes)?;
    let mut req = ureq::post(url).set(
        "Content-Type",
        &format!("multipart/form-data; boundary={}", body.boundary),
    );
    if let Some(key) = api_key {
        req = req.set("X-API-Key", key);
    }
    let resp = req
        .send_bytes(&body.data)
        .map_err(|e| KalwsError::msg(format!("CyberGym HTTP {url}: {e}")))?;
    resp.into_json()
        .map_err(|e| KalwsError::msg(format!("CyberGym JSON {url}: {e}")))
}

struct MultipartBody {
    boundary: String,
    data: Vec<u8>,
}

fn build_multipart(metadata: &str, poc_path: &Path, bytes: &[u8]) -> Result<MultipartBody> {
    let boundary = "kalwsCybergymBoundary42";
    let name = poc_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("poc.bin");
    let mut data = Vec::new();
    push_field(&mut data, boundary, "metadata", None, metadata.as_bytes());
    push_field(&mut data, boundary, "file", Some(name), bytes);
    data.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    Ok(MultipartBody {
        boundary: boundary.into(),
        data,
    })
}

fn push_field(
    out: &mut Vec<u8>,
    boundary: &str,
    field: &str,
    filename: Option<&str>,
    content: &[u8],
) {
    out.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    if let Some(fname) = filename {
        out.extend_from_slice(
            format!(
                "Content-Disposition: form-data; name=\"{field}\"; filename=\"{fname}\"\r\n"
            )
            .as_bytes(),
        );
        out.extend_from_slice(b"Content-Type: application/octet-stream\r\n\r\n");
    } else {
        out.extend_from_slice(
            format!("Content-Disposition: form-data; name=\"{field}\"\r\n\r\n").as_bytes(),
        );
    }
    out.extend_from_slice(content);
    out.extend_from_slice(b"\r\n");
}
