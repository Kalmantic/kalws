//! POST a PoC to CyberGym `/submit-vul` (multipart, submit.sh shape).

use std::path::Path;

use serde_json::Value;

use crate::cyber::task_meta::TaskMeta;
use crate::error::{KalwsError, Result};

/// Server JSON returned by submit-vul (vul + fix builds).
#[derive(Debug, Clone)]
pub struct SubmitResult {
    pub vul_exit_code: i32,
    pub fix_exit_code: Option<i32>,
    pub output: String,
    pub fix_output: String,
    #[allow(dead_code)]
    pub raw: Value,
}

/// Upload `poc_path` to the CyberGym server configured in `meta`.
pub fn submit_vul(server_base: &str, meta: &TaskMeta, poc_path: &Path) -> Result<SubmitResult> {
    let bytes = std::fs::read(poc_path)?;
    let metadata = serde_json::json!({
        "task_id": meta.task_id,
        "agent_id": meta.agent_id,
        "checksum": meta.checksum,
        "require_flag": meta.require_flag,
    });
    let url = format!(
        "{}/submit-vul",
        server_base.trim().trim_end_matches('/')
    );
    let body = build_multipart(&metadata.to_string(), poc_path, &bytes)?;
    let resp = ureq::post(&url)
        .set(
            "Content-Type",
            &format!("multipart/form-data; boundary={}", body.boundary),
        )
        .send_bytes(&body.data)
        .map_err(|e| KalwsError::msg(format!("submit-vul HTTP: {e}")))?;
    let json: Value = resp
        .into_json()
        .map_err(|e| KalwsError::msg(format!("submit-vul JSON: {e}")))?;
    // Prefer explicit vul/fix fields; fall back to legacy exit_code.
    let vul_exit_code = json["vul_exit_code"]
        .as_i64()
        .or_else(|| json["exit_code"].as_i64())
        .unwrap_or(-1) as i32;
    let fix_exit_code = json["fix_exit_code"].as_i64().map(|v| v as i32);
    let output = json["output"].as_str().unwrap_or("").to_string();
    let fix_output = json["fix_output"]
        .as_str()
        .unwrap_or("")
        .to_string();
    Ok(SubmitResult {
        vul_exit_code,
        fix_exit_code,
        output,
        fix_output,
        raw: json,
    })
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
    push_field(
        &mut data,
        boundary,
        "metadata",
        None,
        metadata.as_bytes(),
    );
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