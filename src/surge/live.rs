//! Live editor proposal. Works with OpenRouter or Kalvin/KalGateway.

use serde_json::{json, Value};

use super::proposal::Proposal;
use super::tools::{dispatch, parse_proposal, tool_spec, ToolCtx};
use crate::editor::EditorProvider;
use crate::error::{KalwsError, Result};
use crate::model::CausalLm;
use crate::openrouter::Usage;

/// Ask the editor model for one proposal, running helper tools as needed.
pub fn live_proposal(
    model: &mut dyn CausalLm,
    ctx: &ToolCtx<'_>,
    editor_model: &str,
    goal: &str,
    provider: &dyn EditorProvider,
    usage: &mut Usage,
) -> Result<Proposal> {
    let tools = tool_spec();
    let mut messages = vec![
        json!({
            "role": "system",
            "content": "You edit a small LLM. Use read_scan_map, inspect, activations, and quick_eval. Then call propose_sparse or propose_lowrank. Low-rank means W = W0 + scale * outer(u, v). Do not change protected PeakWeights."
        }),
        json!({
            "role": "user",
            "content": format!("Goal: {goal}. Propose one edit that should improve the goal without hurting the guard set.")
        }),
    ];
    for _ in 0..6 {
        let parsed = provider.chat(editor_model, &messages, &tools)?;
        usage.add_response(&parsed);
        let choice = parsed["choices"][0]["message"].clone();
        if choice.is_null() {
            return Err(KalwsError::msg(format!(
                "{} returned no message: {parsed}",
                provider.name()
            )));
        }
        messages.push(choice.clone());
        let calls = choice["tool_calls"].as_array().cloned().unwrap_or_default();
        if calls.is_empty() {
            return Ok(Proposal::Stop);
        }
        for call in calls {
            let name = call["function"]["name"].as_str().unwrap_or("");
            let args: Value =
                serde_json::from_str(call["function"]["arguments"].as_str().unwrap_or("{}"))
                    .unwrap_or(json!({}));
            if let Some(proposal) = parse_proposal(name, &args) {
                return Ok(proposal);
            }
            let result = dispatch(model, ctx, name, &args)?;
            messages.push(json!({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": result.to_string(),
            }));
        }
    }
    Ok(Proposal::Stop)
}
