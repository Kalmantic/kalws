//! Editor agent loop for scan.
//!
//! `--editor-provider openrouter|kalvin` chooses the backend.
//! `--editor-model` is the provider model id.
//! If the provider has no key, the local tools still run as a dry-run.

use serde_json::{json, Value};

use super::agent_tools::{dispatch_tool, probe_activations, tool_spec};
use super::peakweights::CriticalWeight;
use crate::editor::{provider_from_name, ChatOpts, EditorProvider};
use crate::error::{KalwsError, Result};
use crate::model::CausalLm;
use crate::openrouter::Usage;

/// Inputs for one scan agent run.
pub struct AgentRun<'a> {
    pub model_dir: &'a std::path::Path,
    pub peak: &'a [CriticalWeight],
    pub eval_text: &'a str,
    pub probes: &'a [String],
    pub editor_model: &'a str,
    pub editor_provider: &'a str,
    pub dry_run: bool,
}

/// Run the agent, or a dry-run if the provider is not ready.
pub fn run_agent(model: &mut dyn CausalLm, run: AgentRun<'_>) -> Result<Value> {
    let provider = provider_from_name(run.editor_provider)?;
    let dry = run.dry_run || !provider.ready();
    if dry {
        eprintln!(
            "agent dry-run: {} is not ready (or --dry-run). Running local tools only.",
            provider.name()
        );
        return dry_run_tools(model, run.model_dir, run.peak, run.eval_text, run.probes);
    }
    live_loop(
        model,
        run.model_dir,
        run.peak,
        run.eval_text,
        run.probes,
        run.editor_model,
        provider.as_ref(),
    )
}

fn dry_run_tools(
    model: &mut dyn CausalLm,
    model_dir: &std::path::Path,
    peak: &[CriticalWeight],
    eval_text: &str,
    probes: &[String],
) -> Result<Value> {
    let inspect = dispatch_tool(model, model_dir, peak, eval_text, probes, "inspect", &json!({}))?;
    let score = dispatch_tool(model, model_dir, peak, eval_text, probes, "score", &json!({}))?;
    let acts = probe_activations(model, model_dir, probes)?;
    let sample = peak.first().map(|w| {
        dispatch_tool(
            model,
            model_dir,
            peak,
            eval_text,
            probes,
            "knockout",
            &json!({"tensor": w.tensor, "row": w.row, "col": w.col}),
        )
    });
    let knockout = match sample {
        Some(result) => result?,
        None => json!(null),
    };
    Ok(json!({
        "mode": "dry-run",
        "inspect": inspect,
        "score": score,
        "probe_activations": acts,
        "sample_knockout": knockout,
        "note": "Set the provider key to let a frontier model call knockout, inspect, and score."
    }))
}

fn live_loop(
    model: &mut dyn CausalLm,
    model_dir: &std::path::Path,
    peak: &[CriticalWeight],
    eval_text: &str,
    probes: &[String],
    editor_model: &str,
    provider: &dyn EditorProvider,
) -> Result<Value> {
    let tools = tool_spec();
    let mut messages = vec![
        json!({
            "role": "system",
            "content": "You find weights that matter for a skill. Use inspect, score, and knockout. Reply with a short JSON list of tensor/row/col when done."
        }),
        json!({
            "role": "user",
            "content": format!(
                "PeakWeights shortlisted {} weights. Probe count: {}. Propose which ones look skill-critical.",
                peak.len(),
                probes.len()
            )
        }),
    ];

    let mut transcript = Vec::new();
    let mut usage = Usage::default();
    for _turn in 0..6 {
        let parsed = provider.chat(editor_model, &messages, &tools, &ChatOpts::default())?;
        usage.add_response(&parsed);
        transcript.push(parsed.clone());
        let choice = parsed["choices"][0]["message"].clone();
        if choice.is_null() {
            return Err(KalwsError::msg(format!(
                "{} returned no message: {parsed}",
                provider.name()
            )));
        }
        messages.push(choice.clone());
        let tool_calls = choice["tool_calls"].as_array().cloned().unwrap_or_default();
        if tool_calls.is_empty() {
            break;
        }
        for call in tool_calls {
            let name = call["function"]["name"].as_str().unwrap_or("");
            let args: Value =
                serde_json::from_str(call["function"]["arguments"].as_str().unwrap_or("{}"))
                    .unwrap_or(json!({}));
            let result = dispatch_tool(model, model_dir, peak, eval_text, probes, name, &args)?;
            messages.push(json!({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": result.to_string(),
            }));
        }
    }
    Ok(json!({
        "mode": "live",
        "editor_provider": provider.name(),
        "editor_model": editor_model,
        "tokens": usage.total_tokens(),
        "usd": usage.usd,
        "transcript": transcript
    }))
}
