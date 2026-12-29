//! Editor provider URL joining and readiness.

use kalws::editor::{chat_completions_url, provider_from_name, ChatOpts, KalvinEditor};

#[test]
fn kalvin_url_accepts_confirmed_kalgateway_shapes() {
    assert_eq!(
        chat_completions_url("http://127.0.0.1:8080/v1"),
        "http://127.0.0.1:8080/v1/chat/completions"
    );
    assert_eq!(
        chat_completions_url("http://127.0.0.1:8000"),
        "http://127.0.0.1:8000/v1/chat/completions"
    );
    assert_eq!(
        chat_completions_url("http://127.0.0.1:8080/v1/chat/completions"),
        "http://127.0.0.1:8080/v1/chat/completions"
    );
}

#[test]
fn unknown_provider_is_rejected() {
    assert!(provider_from_name("nope").is_err());
    assert!(provider_from_name("openrouter").is_ok());
    assert!(provider_from_name("kalvin").is_ok());
}

#[test]
fn kalvin_is_not_ready_without_env() {
    // This test does not invent a hosted URL. Missing env means dry-run/mock.
    let editor = KalvinEditor {
        key: None,
        base_url: None,
    };
    assert!(!kalws::editor::EditorProvider::ready(&editor));
}

#[test]
fn chat_opts_default_sets_output_cap_and_timeout() {
    let opts = ChatOpts::default();
    assert_eq!(opts.max_completion_tokens, 1024);
    assert_eq!(opts.http_timeout_secs, 120);
}
