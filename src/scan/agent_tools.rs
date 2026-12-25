//! Local tools the OpenRouter agent can call: knockout, inspect, and score.

use serde_json::{json, Value};

use super::knockout::{sweep_shortlist, SweepArgs};
use super::peakweights::CriticalWeight;
use crate::error::Result;
use crate::eval::{load_tokenizer, score_text};
use crate::model::weights::ActivationCapture;
use crate::model::CausalLm;

pub(super) fn dispatch_tool(
    model: &mut dyn CausalLm,
    model_dir: &std::path::Path,
    peak: &[CriticalWeight],
    eval_text: &str,
    probes: &[String],
    name: &str,
    args: &Value,
) -> Result<Value> {
    match name {
        "inspect" => inspect(model, peak, args),
        "score" => score(model, model_dir, eval_text, probes),
        "knockout" | "run_knockout" => knockout(model, model_dir, eval_text, probes, args),
        "probe_activations" => probe_activations(model, model_dir, probes),
        other => Ok(json!({ "error": format!("unknown tool {other}") })),
    }
}

fn inspect(model: &dyn CausalLm, peak: &[CriticalWeight], args: &Value) -> Result<Value> {
    let tensor = args["tensor"].as_str().unwrap_or("");
    if tensor.is_empty() {
        return Ok(json!({
            "top": peak.iter().take(10).collect::<Vec<_>>(),
            "tensors": model.scored_tensors(),
        }));
    }
    let (rows, cols) = model.tensor_shape(tensor)?;
    if let (Some(row), Some(col)) = (args["row"].as_u64(), args["col"].as_u64()) {
        let value = model.get_weight(tensor, row as usize, col as usize)?;
        return Ok(json!({ "tensor": tensor, "row": row, "col": col, "value": value, "shape": [rows, cols] }));
    }
    Ok(json!({ "tensor": tensor, "shape": [rows, cols] }))
}

fn score(
    model: &mut dyn CausalLm,
    model_dir: &std::path::Path,
    eval_text: &str,
    probes: &[String],
) -> Result<Value> {
    let tokenizer = load_tokenizer(model_dir)?;
    let eval = score_text(model, &tokenizer, eval_text, 128)?;
    let probe = if probes.is_empty() {
        None
    } else {
        Some(crate::eval::score_probes(model, &tokenizer, probes, 64)?)
    };
    Ok(json!({ "eval": eval, "probe": probe }))
}

fn knockout(
    model: &mut dyn CausalLm,
    model_dir: &std::path::Path,
    eval_text: &str,
    probes: &[String],
    args: &Value,
) -> Result<Value> {
    let tokenizer = load_tokenizer(model_dir)?;
    let baseline = score_text(model, &tokenizer, eval_text, 128)?;
    let tensor = args["tensor"].as_str().unwrap_or("");
    let row = args["row"].as_u64().unwrap_or(0) as usize;
    let col = args["col"].as_u64().unwrap_or(0) as usize;
    let item = CriticalWeight {
        rank: 1,
        layer: None,
        tensor: tensor.into(),
        row,
        col,
        value: model.get_weight(tensor, row, col).unwrap_or(0.0),
        score: 0.0,
    };
    let report = sweep_shortlist(
        model,
        &SweepArgs {
            tokenizer: &tokenizer,
            eval_text,
            probes: Some(probes),
            max_tokens: 128,
            baseline: &baseline,
            probe_baseline: None,
            confirm_threshold: 0.0,
        },
        &[item],
    )?;
    Ok(serde_json::to_value(report)?)
}

pub(super) fn probe_activations(
    model: &mut dyn CausalLm,
    model_dir: &std::path::Path,
    probes: &[String],
) -> Result<Value> {
    let tokenizer = load_tokenizer(model_dir)?;
    let mut capture = ActivationCapture::default();
    for probe in probes.iter().take(4) {
        let ids = crate::eval::encode(&tokenizer, probe, 48)?;
        let _ = model.forward_capture(&ids, &mut capture)?;
    }
    let mut summary = serde_json::Map::new();
    for (name, vec) in capture.max_abs.iter().take(8) {
        let max = vec.iter().copied().fold(0.0f32, f32::max);
        summary.insert(name.clone(), json!(max));
    }
    Ok(Value::Object(summary))
}

pub(super) fn tool_spec() -> Value {
    json!([
        tool("inspect", "Inspect a tensor, row, or weight, or list the scan shortlist", json!({
            "tensor": {"type": "string"},
            "row": {"type": "integer"},
            "col": {"type": "integer"}
        })),
        tool("score", "Score eval text and skill probes", json!({})),
        tool("knockout", "Zero one weight and measure PPL change", json!({
            "tensor": {"type": "string"},
            "row": {"type": "integer"},
            "col": {"type": "integer"}
        })),
        tool("probe_activations", "Max activations on the probe prompts", json!({}))
    ])
}

fn tool(name: &str, description: &str, properties: Value) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": { "type": "object", "properties": properties }
        }
    })
}
