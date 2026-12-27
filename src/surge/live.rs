//! Live editor proposal. Works with OpenRouter or Kalvin/KalGateway.

use serde_json::{json, Value};

use super::guard::proposal_hit;
use super::parse::parse_proposal_with;
use super::proposal::Proposal;
use super::tools::{dispatch, tool_spec, ToolCtx};
use crate::editor::{ChatOpts, EditorProvider};
use crate::error::{KalwsError, Result};
use crate::model::CausalLm;
use crate::openrouter::Usage;

/// Ask the editor model for one proposal, running helper tools as needed.
pub fn live_proposal(
    model: &mut dyn CausalLm,
    ctx: &mut ToolCtx<'_>,
    editor_model: &str,
    goal: &str,
    provider: &dyn EditorProvider,
    usage: &mut Usage,
    history: &[String],
) -> Result<(Proposal, Vec<Value>)> {
    let tools = tool_spec(ctx.blind);
    let mut messages = vec![
        json!({
            "role": "system",
            "content": system_prompt(ctx.blind)
        }),
        json!({
            "role": "user",
            "content": user_prompt(goal, history, ctx)
        }),
    ];
    let mut log = Vec::new();
    for round in 0..10 {
        let parsed = provider.chat(editor_model, &messages, &tools, &ChatOpts::default())?;
        usage.add_response(&parsed);
        log.push(json!({
            "round": round,
            "response_model": parsed["model"],
            "message": parsed["choices"][0]["message"],
            "usage": parsed["usage"]
        }));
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
            return Ok((Proposal::Stop, log));
        }
        for call in calls {
            let name = call["function"]["name"].as_str().unwrap_or("");
            let args = match parse_args(&call) {
                Ok(v) => v,
                Err(err) => {
                    messages.push(tool_reply(&call, json!({"error": err})));
                    continue;
                }
            };
            let result = match parse_proposal_with(Some(&*model), Some(ctx.vectors), name, &args) {
                Ok(Some(proposal)) => match proposal_hit(model, &proposal, ctx.protect)? {
                    Some((tensor, row, col)) => json!({
                        "error": format!(
                            "proposal touches protected PeakWeight {tensor}[{row}, {col}]"
                        )
                    }),
                    None => return Ok((proposal, log)),
                },
                Ok(None) => dispatch(model, ctx, name, &args)?,
                Err(err) => json!({"error": err.to_string()}),
            };
            messages.push(tool_reply(&call, result));
        }
    }
    Ok((Proposal::Stop, log))
}

fn system_prompt(blind: bool) -> String {
    if blind {
        "You edit a small LLM without a PeakWeights map. Use inspect, mean_input, contrast_direction, activations, and quick_eval. Prefer propose_rank1 with vector ids from mean_input / contrast_direction (multiple edits allowed). Sparse edits are {tensor, row, col, delta} or {tensor, row, col, value}. Small, targeted changes are more likely to be accepted.".into()
    } else {
        "You edit a small LLM. Use read_scan_map, list_protected, inspect, mean_input, contrast_direction, activations, and quick_eval. Prefer propose_rank1 with vector ids, or propose_sparse / propose_lowrank. Sparse edits are {tensor, row, col, delta} or {tensor, row, col, value}. Call list_protected and do not change those PeakWeights. Small, targeted changes are more likely to be accepted.".into()
    }
}

fn user_prompt(goal: &str, history: &[String], ctx: &ToolCtx<'_>) -> String {
    let mut text = format!(
        "Goal: {goal}. Propose one edit that should improve the goal without hurting the guard set."
    );
    if !ctx.blind {
        let protected = ctx.protect.listed();
        if !protected.is_empty() {
            text.push_str("\nProtected PeakWeights (do not edit):\n");
            for (tensor, row, col) in protected {
                text.push_str(&format!("- {tensor}[{row}, {col}]\n"));
            }
        }
    }
    if !history.is_empty() {
        text.push_str("\nPrevious iterations and their outcomes:\n");
        text.push_str(&history.join("\n"));
    }
    text
}

fn parse_args(call: &Value) -> std::result::Result<Value, String> {
    let raw = call["function"]["arguments"].as_str().unwrap_or("{}");
    serde_json::from_str(raw).map_err(|e| format!("tool arguments were not JSON: {e}"))
}

fn tool_reply(call: &Value, result: Value) -> Value {
    json!({
        "role": "tool",
        "tool_call_id": call["id"],
        "content": result.to_string(),
    })
}
