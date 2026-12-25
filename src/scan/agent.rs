//! Optional OpenRouter agent loop.
//!
//! A frontier model gets tools: layer stats, probe activations, and knockout.
//! If `OPENROUTER_API_KEY` is missing, we run a dry-run that still exercises
//! the local tools and prints what would have been sent.

use serde_json::{json, Value};

use super::agent_tools::{dispatch_tool, layer_stats, probe_activations, tool_spec};
use super::knockout::{sweep_shortlist, SweepArgs};
use super::peakweights::CriticalWeight;
use crate::error::{KalwsError, Result};
use crate::eval::{load_tokenizer, score_text};
use crate::model::CausalLm;

/// Run the agent, or a dry-run if no API key is set.
pub fn run_agent(
    model: &mut dyn CausalLm,
    model_dir: &std::path::Path,
    peak: &[CriticalWeight],
    eval_text: &str,
    probes: &[String],
    agent_model: &str,
    dry_run: bool,
) -> Result<Value> {
    let key = std::env::var("OPENROUTER_API_KEY").ok();
    let dry = dry_run || key.is_none();
    if dry {
        eprintln!("agent dry-run: no OPENROUTER_API_KEY (or --dry-run). Running local tools only.");
        return dry_run_tools(model, model_dir, peak, eval_text, probes);
    }
    live_loop(
        model,
        model_dir,
        peak,
        eval_text,
        probes,
        agent_model,
        key.as_deref().unwrap(),
    )
}

fn dry_run_tools(
    model: &mut dyn CausalLm,
    model_dir: &std::path::Path,
    peak: &[CriticalWeight],
    eval_text: &str,
    probes: &[String],
) -> Result<Value> {
    let stats = layer_stats(peak);
    let acts = probe_activations(model, model_dir, probes)?;
    let tokenizer = load_tokenizer(model_dir)?;
    let baseline = score_text(model, &tokenizer, eval_text, 64)?;
    let sample: Vec<_> = peak.iter().take(3).cloned().collect();
    let report = sweep_shortlist(
        model,
        &SweepArgs {
            tokenizer: &tokenizer,
            eval_text,
            probes: Some(probes),
            max_tokens: 64,
            baseline: &baseline,
            probe_baseline: None,
            confirm_threshold: 0.0,
        },
        &sample,
    )?;
    Ok(json!({
        "mode": "dry-run",
        "layer_stats": stats,
        "probe_activations": acts,
        "sample_knockout": report,
        "note": "Set OPENROUTER_API_KEY to let a frontier model propose weights."
    }))
}

fn live_loop(
    model: &mut dyn CausalLm,
    model_dir: &std::path::Path,
    peak: &[CriticalWeight],
    eval_text: &str,
    probes: &[String],
    agent_model: &str,
    key: &str,
) -> Result<Value> {
    let tools = tool_spec();
    let mut messages = vec![
        json!({
            "role": "system",
            "content": "You help find weights that matter for a skill. Use the tools. Reply with a short JSON list of tensor/row/col when done."
        }),
        json!({
            "role": "user",
            "content": format!(
                "PeakWeights already shortlisted {} weights. Probe count: {}. Propose which ones look skill-critical.",
                peak.len(),
                probes.len()
            )
        }),
    ];

    let mut transcript = Vec::new();
    for _turn in 0..4 {
        let body = json!({
            "model": agent_model,
            "messages": messages,
            "tools": tools,
        });
        let resp = ureq::post("https://openrouter.ai/api/v1/chat/completions")
            .set("Authorization", &format!("Bearer {key}"))
            .set("Content-Type", "application/json")
            .send_json(body)
            .map_err(|e| KalwsError::msg(format!("OpenRouter: {e}")))?;
        let parsed: Value = resp
            .into_json()
            .map_err(|e| KalwsError::msg(format!("OpenRouter JSON: {e}")))?;
        transcript.push(parsed.clone());
        let choice = parsed["choices"][0]["message"].clone();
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
    Ok(json!({ "mode": "live", "transcript": transcript }))
}
