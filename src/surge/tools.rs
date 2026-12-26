//! Tools the surge editor can call.

use serde_json::{json, Value};

use super::goal::{score_goal, GoalSpec};
use super::guard::ProtectSet;
use crate::error::Result;
use crate::eval::{encode, load_tokenizer};
use crate::model::weights::ActivationCapture;
use crate::model::CausalLm;
use crate::scan::map::KwsMap;

/// Shared state the tools read.
pub struct ToolCtx<'a> {
    pub model_dir: &'a std::path::Path,
    pub map_path: Option<&'a std::path::Path>,
    pub probes: &'a [String],
    pub spec: &'a GoalSpec,
    pub protect: &'a ProtectSet,
}

pub fn dispatch(
    model: &mut dyn CausalLm,
    ctx: &ToolCtx<'_>,
    name: &str,
    args: &Value,
) -> Result<Value> {
    match name {
        "read_scan_map" => read_map(ctx),
        "list_protected" => Ok(protected_json(ctx.protect)),
        "inspect" => inspect(model, args),
        "activations" => activations(model, ctx.model_dir, ctx.probes),
        "quick_eval" => {
            let score = score_goal(model, ctx.model_dir, ctx.spec)?;
            Ok(serde_json::to_value(score)?)
        }
        "propose_sparse" | "propose_lowrank" => Ok(json!({
            "note": "proposals are applied by the loop, not by the tool itself",
            "args": args
        })),
        other => Ok(json!({ "error": format!("unknown tool {other}") })),
    }
}

pub fn tool_spec() -> Value {
    json!([
        tool("read_scan_map", "Read the scan map shortlist and the protected PeakWeights", json!({})),
        tool("list_protected", "List PeakWeights frozen by --protect-top. Do not edit these.", json!({})),
        tool("inspect", "Inspect a tensor, row, column, or one weight", json!({
            "tensor": {"type": "string"},
            "row": {"type": "integer"},
            "col": {"type": "integer"}
        })),
        tool("activations", "Max activations on the skill probes", json!({})),
        tool("quick_eval", "Score the goal metric and the guard set", json!({})),
        tool("propose_sparse", "Propose sparse edits. Each edit: {tensor, row, col, value} sets the weight to value, or {tensor, row, col, delta} adds delta to the current weight.", json!({
            "edits": {"type": "array", "items": {"type": "object", "properties": {
                "tensor": {"type": "string"},
                "row": {"type": "integer"},
                "col": {"type": "integer"},
                "value": {"type": "number", "description": "new absolute weight"},
                "delta": {"type": "number", "description": "amount added to the current weight"}
            }, "required": ["tensor", "row", "col"]}}
        })),
        tool("propose_lowrank", "Propose W = W0 + scale * U V^T", json!({
            "tensor": {"type": "string"},
            "rank": {"type": "integer"},
            "scale": {"type": "number"},
            "u": {"type": "array"},
            "v": {"type": "array"}
        }))
    ])
}

fn read_map(ctx: &ToolCtx<'_>) -> Result<Value> {
    let Some(path) = ctx.map_path else {
        return Ok(json!({
            "error": "no --map was passed",
            "protected": protected_json(ctx.protect),
        }));
    };
    let map = KwsMap::read(path)?;
    Ok(json!({
        "model_sha256": map.model_sha256,
        "weights": map.weights.iter().take(20).collect::<Vec<_>>(),
        "skill_weights": map.skill_weights.iter().take(20).collect::<Vec<_>>(),
        "protected": protected_json(ctx.protect),
    }))
}

fn protected_json(protect: &ProtectSet) -> Value {
    let weights: Vec<Value> = protect
        .listed()
        .into_iter()
        .map(|(tensor, row, col)| json!({"tensor": tensor, "row": row, "col": col}))
        .collect();
    json!({
        "count": weights.len(),
        "weights": weights,
        "note": "These PeakWeights are frozen. A proposal that touches one is rejected."
    })
}

fn inspect(model: &dyn CausalLm, args: &Value) -> Result<Value> {
    let tensor = args["tensor"].as_str().unwrap_or("");
    if tensor.is_empty() {
        return Ok(json!({ "tensors": model.scored_tensors() }));
    }
    let (rows, cols) = model.tensor_shape(tensor)?;
    if let (Some(row), Some(col)) = (args["row"].as_u64(), args["col"].as_u64()) {
        let value = model.get_weight(tensor, row as usize, col as usize)?;
        return Ok(json!({ "tensor": tensor, "row": row, "col": col, "value": value }));
    }
    if let Some(row) = args["row"].as_u64() {
        let data = model.tensor_f32(tensor)?;
        let start = row as usize * cols;
        return Ok(json!({ "tensor": tensor, "row": row, "values": &data[start..start + cols] }));
    }
    if let Some(col) = args["col"].as_u64() {
        let data = model.tensor_f32(tensor)?;
        let col = col as usize;
        let values: Vec<f32> = (0..rows).map(|r| data[r * cols + col]).collect();
        return Ok(json!({ "tensor": tensor, "col": col, "values": values }));
    }
    Ok(json!({ "tensor": tensor, "shape": [rows, cols] }))
}

fn activations(
    model: &mut dyn CausalLm,
    model_dir: &std::path::Path,
    probes: &[String],
) -> Result<Value> {
    let tokenizer = load_tokenizer(model_dir)?;
    let mut capture = ActivationCapture::default();
    for probe in probes.iter().take(4) {
        let ids = encode(&tokenizer, probe, 48)?;
        let _ = model.forward_capture(&ids, &mut capture)?;
    }
    let mut summary = serde_json::Map::new();
    for (name, vec) in capture.max_abs.iter().take(8) {
        let max = vec.iter().copied().fold(0.0f32, f32::max);
        summary.insert(name.clone(), json!(max));
    }
    Ok(Value::Object(summary))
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
