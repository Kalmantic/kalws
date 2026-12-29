//! HTTP chat-completions call used by editor providers.

use std::time::Duration;

use serde_json::{json, Value};

use super::ChatOpts;
use crate::error::{KalwsError, Result};

/// JSON body for OpenAI-compatible chat completions.
pub fn build_chat_body(
    model: &str,
    messages: &[Value],
    tools: &Value,
    opts: &ChatOpts,
) -> Value {
    // Always send temperature + seed so runs are reproducible and logged.
    let mut body = json!({
        "model": model,
        "messages": messages,
        "tools": tools,
        "temperature": opts.temperature,
        "max_tokens": opts.max_completion_tokens,
    });
    if let Some(seed) = opts.seed {
        body["seed"] = json!(seed);
    }
    body
}

/// True when the error looks like an HTTP/socket timeout.
pub fn is_http_timeout(err: &KalwsError) -> bool {
    let s = err.to_string().to_ascii_lowercase();
    s.contains("timed out") || s.contains("timeout")
}

pub(super) fn post_chat(
    url: &str,
    key: &str,
    model: &str,
    messages: &[Value],
    tools: &Value,
    opts: &ChatOpts,
    openrouter_headers: bool,
) -> Result<Value> {
    let attempts = if opts.retry_on_timeout { 2 } else { 1 };
    let mut last = None;
    for attempt in 1..=attempts {
        match post_chat_once(url, key, model, messages, tools, opts, openrouter_headers) {
            Ok(v) => return Ok(v),
            Err(e) if is_http_timeout(&e) && attempt < attempts => {
                eprintln!("[editor] HTTP timeout; retrying once ({attempt}/{attempts})");
                last = Some(e);
            }
            Err(e) => return Err(e),
        }
    }
    Err(last.unwrap_or_else(|| KalwsError::msg("editor HTTP timeout")))
}

fn post_chat_once(
    url: &str,
    key: &str,
    model: &str,
    messages: &[Value],
    tools: &Value,
    opts: &ChatOpts,
    openrouter_headers: bool,
) -> Result<Value> {
    let body = build_chat_body(model, messages, tools, opts);
    let timeout = Duration::from_secs(opts.http_timeout_secs.max(1));
    let mut req = ureq::post(url)
        .set("Authorization", &format!("Bearer {key}"))
        .set("Content-Type", "application/json")
        .timeout(timeout);
    if openrouter_headers {
        req = req
            .set("HTTP-Referer", "https://github.com/Kalmantic/kalws")
            .set("X-Title", "kalws");
    }
    let resp = req
        .send_json(body)
        .map_err(|e| KalwsError::msg(format!("editor HTTP: {e}")))?;
    resp.into_json()
        .map_err(|e| KalwsError::msg(format!("editor JSON: {e}")))
}
