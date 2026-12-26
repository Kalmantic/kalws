//! Fixture: OpenRouter-shaped Gemini tool call for google/gemini-4-neon.
//!
//! Example (not executed here; needs OPENROUTER_API_KEY):
//! ```bash
//! kalws surge --model $KALWS_MODEL \
//!   --goal "raise cyber partial credit" \
//!   --editor-provider openrouter \
//!   --editor-model google/gemini-4-neon \
//!   --blind --mock-editor false \
//!   --max-iters 4 --output /tmp/kalws-gemini-patch \
//!   --trace /tmp/gemini-surge.jsonl
//! ```

use kalws::surge::parse::parse_proposal_with;
use kalws::surge::vectors::VectorStore;
use serde_json::json;

/// Gemini via OpenRouter returns OpenAI-compatible tool_calls. Arguments are a
/// JSON string. This fixture matches that shape for propose_rank1.
#[test]
fn gemini_openrouter_propose_rank1_fixture() {
    let fixture = json!({
        "id": "gen-gemini-neon",
        "model": "google/gemini-4-neon",
        "choices": [{
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_rank1_1",
                    "type": "function",
                    "function": {
                        "name": "propose_rank1",
                        "arguments": "{\"edits\":[{\"tensor\":\"model.layers.0.mlp.down_proj.weight\",\"u_id\":\"v0\",\"v_id\":\"v1\",\"scale\":-0.01}]}"
                    }
                }]
            }
        }],
        "usage": {
            "prompt_tokens": 1200,
            "completion_tokens": 48,
            "total_tokens": 1248,
            "cost": 0.0021
        }
    });

    let choice = &fixture["choices"][0]["message"];
    let call = &choice["tool_calls"][0];
    assert_eq!(call["function"]["name"], "propose_rank1");
    assert_eq!(fixture["model"], "google/gemini-4-neon");

    let args: serde_json::Value =
        serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
    let mut store = VectorStore::default();
    let u = store.insert(vec![1.0, 0.0, 0.0]);
    let v = store.insert(vec![0.0, 1.0]);
    assert_eq!(u, "v0");
    assert_eq!(v, "v1");

    let proposal = parse_proposal_with(None, Some(&store), "propose_rank1", &args)
        .unwrap()
        .unwrap();
    match proposal {
        kalws::surge::proposal::Proposal::Rank1 { edits } => {
            assert_eq!(edits.len(), 1);
            assert_eq!(edits[0].tensor, "model.layers.0.mlp.down_proj.weight");
            assert_eq!(edits[0].scale, -0.01);
            assert_eq!(edits[0].u, vec![1.0, 0.0, 0.0]);
            assert_eq!(edits[0].v, vec![0.0, 1.0]);
        }
        other => panic!("expected rank1, got {other:?}"),
    }
}

#[test]
fn gemini_fixture_usage_has_cost() {
    let usage = json!({
        "prompt_tokens": 1200,
        "completion_tokens": 48,
        "cost": 0.0021
    });
    let mut acc = kalws::openrouter::Usage::default();
    acc.add_response(&json!({ "usage": usage }));
    assert_eq!(acc.prompt_tokens, 1200);
    assert_eq!(acc.completion_tokens, 48);
    assert!((acc.usd - 0.0021).abs() < 1e-9);
}

#[test]
fn glm53_openrouter_propose_rank1_fixture() {
    let fixture = json!({
        "id": "gen-glm-53",
        "model": "z-ai/glm-5.3",
        "choices": [{
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_glm_rank1",
                    "type": "function",
                    "function": {
                        "name": "propose_rank1",
                        "arguments": "{\"edits\":[{\"tensor\":\"model.layers.3.mlp.down_proj.weight\",\"u_id\":\"v0\",\"v_id\":\"v1\",\"scale\":0.02}]}"
                    }
                }]
            }
        }],
        "usage": { "prompt_tokens": 900, "completion_tokens": 64, "cost": 0.0014 }
    });
    let call = &fixture["choices"][0]["message"]["tool_calls"][0];
    let args: serde_json::Value =
        serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
    let mut store = VectorStore::default();
    store.insert(vec![0.5, 0.5]);
    store.insert(vec![1.0, -1.0]);
    let proposal = parse_proposal_with(None, Some(&store), "propose_rank1", &args)
        .unwrap()
        .unwrap();
    match proposal {
        kalws::surge::proposal::Proposal::Rank1 { edits } => {
            assert_eq!(edits[0].tensor, "model.layers.3.mlp.down_proj.weight");
            assert!((edits[0].scale - 0.02).abs() < 1e-6);
        }
        other => panic!("expected rank1, got {other:?}"),
    }
    let mut acc = kalws::openrouter::Usage::default();
    acc.add_response(&fixture);
    assert_eq!(acc.total_tokens(), 964);
    assert!((acc.usd - 0.0014).abs() < 1e-9);
}
