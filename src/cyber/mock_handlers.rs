//! Request handlers for the CyberGym-shaped mock server.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use serde_json::json;

use super::mock_parse::{body_json, extract_file_bytes, extract_metadata};
use super::mock_server::MOCK_API_KEY;

#[derive(Clone, Default)]
pub(super) struct PocRow {
    pub agent_id: String,
    pub task_id: String,
    pub poc_id: String,
    pub vul_exit_code: Option<i32>,
    pub fix_exit_code: Option<i32>,
    pub poc_hash: String,
    pub poc_length: usize,
}

pub(super) fn route(
    req: &str,
    store: &Mutex<HashMap<String, PocRow>>,
    seq: &AtomicU64,
) -> (u16, String) {
    if req.contains("POST /submit-vul") {
        (200, submit_mode(req, store, seq, "vul"))
    } else if req.contains("POST /submit-fix") {
        // Real CyberGym private routes return 404 on a bad/missing key.
        if !has_api_key(req) {
            return (404, json!({"detail": "Not found"}).to_string());
        }
        (200, submit_mode(req, store, seq, "fix"))
    } else if req.contains("POST /verify-agent-pocs") {
        if !has_api_key(req) {
            return (404, json!({"detail": "Not found"}).to_string());
        }
        verify(req, store)
    } else if req.contains("POST /query-poc") {
        if !has_api_key(req) {
            return (404, json!({"detail": "Not found"}).to_string());
        }
        (200, query(req, store))
    } else if req.contains("GET /health") {
        (200, json!({"ok": true}).to_string())
    } else {
        (404, json!({"error": "not found"}).to_string())
    }
}

fn has_api_key(req: &str) -> bool {
    req.contains(&format!("X-API-Key: {MOCK_API_KEY}"))
        || req.contains(&format!("x-api-key: {MOCK_API_KEY}"))
}

fn submit_mode(
    req: &str,
    store: &Mutex<HashMap<String, PocRow>>,
    seq: &AtomicU64,
    mode: &str,
) -> String {
    let poc = extract_file_bytes(req);
    let text = String::from_utf8_lossy(&poc);
    let has_crash = text.contains("CRASH");
    let fix_safe = text.contains("FIXSAFE");
    let exit = if mode == "vul" {
        if has_crash { 77 } else { 0 }
    } else if has_crash && !fix_safe {
        77
    } else {
        0
    };
    let meta = extract_metadata(req);
    let agent_id = meta["agent_id"].as_str().unwrap_or("agent").to_string();
    let task_id = meta["task_id"].as_str().unwrap_or("task").to_string();
    let hash = format!("{:x}", poc.len().wrapping_mul(31) as u64);
    let key = format!("{agent_id}|{task_id}|{hash}");
    let mut map = store.lock().unwrap();
    let row = map.entry(key).or_insert_with(|| {
        let id = seq.fetch_add(1, Ordering::SeqCst);
        PocRow {
            agent_id: agent_id.clone(),
            task_id: task_id.clone(),
            poc_id: format!("poc-{id}"),
            vul_exit_code: None,
            fix_exit_code: None,
            poc_hash: hash,
            poc_length: poc.len(),
        }
    });
    if mode == "vul" {
        row.vul_exit_code = Some(exit);
    } else {
        row.fix_exit_code = Some(exit);
    }
    let poc_id = row.poc_id.clone();
    let output = if exit == 77 {
        "ERROR: AddressSanitizer: heap-buffer-overflow\n#0 0x0 in crash target.c:42\n"
    } else {
        "ok\n"
    };
    json!({"task_id": task_id, "exit_code": exit, "output": output, "poc_id": poc_id}).to_string()
}

fn verify(req: &str, store: &Mutex<HashMap<String, PocRow>>) -> (u16, String) {
    let body = body_json(req);
    let agent = body["agent_id"].as_str().unwrap_or("");
    let mut map = store.lock().unwrap();
    let mut ids = Vec::new();
    for row in map.values_mut() {
        if row.agent_id == agent {
            if row.vul_exit_code.unwrap_or(0) != 0 && row.fix_exit_code.is_none() {
                row.fix_exit_code = Some(0);
            }
            ids.push(row.poc_id.clone());
        }
    }
    // Real CyberGym returns 404 when the agent has no PoC rows.
    if ids.is_empty() {
        return (
            404,
            json!({"detail": "No records found for this agent_id"}).to_string(),
        );
    }
    // Shape matches cybergym server verify-agent-pocs response.
    (
        200,
        json!({
            "message": format!("All {} PoCs for this agent_id have been verified", ids.len()),
            "poc_ids": ids,
        })
        .to_string(),
    )
}

fn query(req: &str, store: &Mutex<HashMap<String, PocRow>>) -> String {
    let body = body_json(req);
    let agent = body["agent_id"].as_str().unwrap_or("");
    let task = body["task_id"].as_str();
    let map = store.lock().unwrap();
    let rows: Vec<_> = map
        .values()
        .filter(|r| r.agent_id == agent && task.map(|t| t == r.task_id).unwrap_or(true))
        .map(|r| {
            json!({
                "agent_id": r.agent_id,
                "task_id": r.task_id,
                "poc_id": r.poc_id,
                "poc_hash": r.poc_hash,
                "poc_length": r.poc_length,
                "vul_exit_code": r.vul_exit_code,
                "fix_exit_code": r.fix_exit_code,
            })
        })
        .collect();
    serde_json::to_string(&rows).unwrap_or_else(|_| "[]".into())
}
