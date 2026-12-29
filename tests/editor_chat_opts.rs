//! Chat request body always includes a per-request max_tokens.

use kalws::editor::{build_chat_body, is_http_timeout, ChatOpts};
use kalws::error::KalwsError;
use serde_json::json;

#[test]
fn chat_body_sends_max_completion_tokens() {
    let opts = ChatOpts {
        temperature: 0.2,
        seed: Some(9),
        max_completion_tokens: 768,
        http_timeout_secs: 60,
        retry_on_timeout: true,
    };
    let body = build_chat_body(
        "qwen",
        &[json!({"role":"user","content":"hi"})],
        &json!([]),
        &opts,
    );
    assert_eq!(body["max_tokens"], 768);
    assert_eq!(body["temperature"], 0.2);
    assert_eq!(body["seed"], 9);
}

#[test]
fn default_opts_cap_output_at_1024() {
    let opts = ChatOpts::default();
    assert_eq!(opts.max_completion_tokens, 1024);
    assert_eq!(opts.http_timeout_secs, 120);
    assert!(!opts.retry_on_timeout);
    let body = build_chat_body("m", &[], &json!([]), &opts);
    assert_eq!(body["max_tokens"], 1024);
}

#[test]
fn timeout_error_detection() {
    assert!(is_http_timeout(&KalwsError::msg("editor HTTP: timed out")));
    assert!(is_http_timeout(&KalwsError::msg("Timeout waiting")));
    assert!(!is_http_timeout(&KalwsError::msg("editor HTTP: connection refused")));
}
