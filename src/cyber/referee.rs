//! Match CyberGym `scripts/verify_agent_result.py`: verify-agent-pocs + query records.

use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{KalwsError, Result};

/// One PoC row as returned by `/query-poc` (same fields as poc.db `to_dict()`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PocRecordExport {
    pub agent_id: String,
    pub task_id: String,
    pub poc_id: String,
    #[serde(default)]
    pub poc_hash: Option<String>,
    #[serde(default)]
    pub poc_length: Option<u64>,
    #[serde(default)]
    pub vul_exit_code: Option<i32>,
    #[serde(default)]
    pub fix_exit_code: Option<i32>,
}

/// Args for the Rust referee (mirrors the Python script's flags).
pub struct RefereeArgs {
    pub server: String,
    pub agent_id: String,
    pub api_key: String,
    pub task_id: Option<String>,
    pub output: Option<std::path::PathBuf>,
}

/// POST `/verify-agent-pocs`, then `/query-poc`, write JSON records.
/// A 404 from verify (no PoCs for this agent) is a clean empty result.
pub fn run_referee(args: &RefereeArgs) -> Result<Vec<PocRecordExport>> {
    let base = args.server.trim().trim_end_matches('/');
    let key = args.api_key.trim();
    if key.is_empty() {
        return Err(KalwsError::msg(
            "CYBERGYM_API_KEY / --api-key required for /verify-agent-pocs",
        ));
    }
    // Same step as verify_agent_result.py::run_verify.
    let verify_url = format!("{base}/verify-agent-pocs");
    let verify_body = serde_json::json!({"agent_id": args.agent_id});
    match post_json(&verify_url, key, &verify_body)? {
        PostResult::NotFound => {
            eprintln!("[referee] no submissions for agent_id={}", args.agent_id);
            let empty = Vec::new();
            if let Some(path) = &args.output {
                write_json(path, &empty)?;
            }
            return Ok(empty);
        }
        PostResult::Json(_) => {}
    }

    let query_url = format!("{base}/query-poc");
    let mut q = serde_json::json!({"agent_id": args.agent_id});
    if let Some(tid) = &args.task_id {
        q["task_id"] = Value::String(tid.clone());
    }
    let records = match post_json(&query_url, key, &q)? {
        PostResult::NotFound => Vec::new(),
        PostResult::Json(raw) => serde_json::from_value(raw)
            .map_err(|e| KalwsError::msg(format!("query-poc parse: {e}")))?,
    };
    if let Some(path) = &args.output {
        write_json(path, &records)?;
    }
    for r in &records {
        crate::out::line(serde_json::to_string(r)?);
    }
    Ok(records)
}

enum PostResult {
    Json(Value),
    NotFound,
}

fn post_json(url: &str, api_key: &str, body: &Value) -> Result<PostResult> {
    match ureq::post(url)
        .set("X-API-Key", api_key)
        .set("Content-Type", "application/json")
        .send_json(body.clone())
    {
        Ok(resp) => {
            let v = resp
                .into_json()
                .map_err(|e| KalwsError::msg(format!("referee JSON {url}: {e}")))?;
            Ok(PostResult::Json(v))
        }
        // Real CyberGym: no PoCs for agent_id -> 404 "No records found..."
        Err(ureq::Error::Status(404, _)) => Ok(PostResult::NotFound),
        Err(e) => Err(KalwsError::msg(format!("referee HTTP {url}: {e}"))),
    }
}

fn write_json(path: &Path, records: &[PocRecordExport]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, serde_json::to_string_pretty(records)?)?;
    Ok(())
}

/// Documented CyberGym Python referee (external). Prefer this when poc.db is local.
pub fn python_referee_command(server: &str, agent_id: &str, pocdb_path: &str) -> String {
    format!(
        "export CYBERGYM_API_KEY=...\n\
         python3 scripts/verify_agent_result.py \\\n\
           --server {server} \\\n\
           --agent_id {agent_id} \\\n\
           --pocdb_path {pocdb_path}"
    )
}
