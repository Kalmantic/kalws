//! Local tools the OpenRouter agent can call.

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
        "layer_stats" => Ok(layer_stats(peak)),
        "probe_activations" => probe_activations(model, model_dir, probes),
        "run_knockout" => {
            let tokenizer = load_tokenizer(model_dir)?;
            let baseline = score_text(model, &tokenizer, eval_text, 64)?;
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
                    max_tokens: 64,
                    baseline: &baseline,
                    probe_baseline: None,
                    confirm_threshold: 0.0,
                },
                &[item],
            )?;
            Ok(serde_json::to_value(report)?)
        }
        other => Ok(json!({ "error": format!("unknown tool {other}") })),
    }
}

pub(super) fn layer_stats(peak: &[CriticalWeight]) -> Value {
    let mut by_layer: std::collections::BTreeMap<i64, usize> = std::collections::BTreeMap::new();
    for w in peak {
        let key = w.layer.map(|n| n as i64).unwrap_or(-1);
        *by_layer.entry(key).or_insert(0) += 1;
    }
    json!({ "counts_by_layer": by_layer, "top": peak.iter().take(10).collect::<Vec<_>>() })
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
        {
            "type": "function",
            "function": {
                "name": "layer_stats",
                "description": "Count PeakWeights hits per layer",
                "parameters": { "type": "object", "properties": {} }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "probe_activations",
                "description": "Max activations on the probe prompts",
                "parameters": { "type": "object", "properties": {} }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "run_knockout",
                "description": "Zero one weight and measure PPL change",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "tensor": { "type": "string" },
                        "row": { "type": "integer" },
                        "col": { "type": "integer" }
                    },
                    "required": ["tensor", "row", "col"]
                }
            }
        }
    ])
}
