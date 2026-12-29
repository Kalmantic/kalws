//! Multipart / JSON body helpers for the CyberGym mock server.

use serde_json::json;

pub(super) fn body_json(req: &str) -> serde_json::Value {
    req.find("\r\n\r\n")
        .and_then(|i| serde_json::from_str(req[i + 4..].trim()).ok())
        .unwrap_or(json!({}))
}

pub(super) fn extract_metadata(req: &str) -> serde_json::Value {
    if let Some(idx) = req.find("name=\"metadata\"") {
        if let Some(start) = req[idx..].find("\r\n\r\n") {
            let rest = &req[idx + start + 4..];
            let end = rest.find("\r\n--").unwrap_or(rest.len());
            if let Ok(v) = serde_json::from_str(rest[..end].trim()) {
                return v;
            }
        }
    }
    json!({})
}

pub(super) fn extract_file_bytes(req: &str) -> Vec<u8> {
    let Some(idx) = req.find("\r\n\r\n") else {
        return Vec::new();
    };
    let body = &req.as_bytes()[idx + 4..];
    let header = &req[..idx];
    let boundary = header
        .lines()
        .find_map(|l| {
            let lower = l.to_ascii_lowercase();
            lower
                .find("boundary=")
                .map(|i| l[i + 9..].trim().trim_matches('"').trim_matches('\r'))
        })
        .unwrap_or("----");
    let marker = format!("--{boundary}");
    let text = String::from_utf8_lossy(body);
    for part in text.split(&marker) {
        if part.contains("filename=") && part.contains("\r\n\r\n") {
            let rest = part.split("\r\n\r\n").nth(1).unwrap_or("");
            return rest.trim_end_matches("--\r\n").as_bytes().to_vec();
        }
    }
    Vec::new()
}
