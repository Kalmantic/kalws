//! Tools the surge editor can call.

use serde_json::{json, Value};

use super::goal::{score_goal, GoalSpec};
use super::proposal::{LowRankEdit, Proposal, SparseEdit};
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
}

pub fn dispatch(
    model: &mut dyn CausalLm,
    ctx: &ToolCtx<'_>,
    name: &str,
    args: &Value,
) -> Result<Value> {
    match name {
        "read_scan_map" => read_map(ctx.map_path),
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

pub fn parse_proposal(name: &str, args: &Value) -> Option<Proposal> {
    match name {
        "propose_sparse" => {
            let edits: Vec<SparseEdit> = serde_json::from_value(args["edits"].clone()).ok()?;
            Some(Proposal::Sparse { edits })
        }
        "propose_lowrank" => {
            let edit: LowRankEdit = serde_json::from_value(args.clone()).ok()?;
            Some(Proposal::LowRank { edit })
        }
        "stop" => Some(Proposal::Stop),
        _ => None,
    }
}

pub fn tool_spec() -> Value {
    json!([
        tool("read_scan_map", "Read the scan map shortlist", json!({})),
        tool("inspect", "Inspect a tensor, row, column, or one weight", json!({
            "tensor": {"type": "string"},
            "row": {"type": "integer"},
            "col": {"type": "integer"}
        })),
        tool("activations", "Max activations on the skill probes", json!({})),
        tool("quick_eval", "Score the goal metric and the guard set", json!({})),
        tool("propose_sparse", "Propose a sparse delta", json!({
            "edits": {"type": "array"}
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

fn read_map(path: Option<&std::path::Path>) -> Result<Value> {
    let Some(path) = path else {
        return Ok(json!({ "error": "no --map was passed" }));
    };
    let map = KwsMap::read(path)?;
    Ok(json!({
        "model_sha256": map.model_sha256,
        "weights": map.weights.iter().take(20).collect::<Vec<_>>(),
        "skill_weights": map.skill_weights.iter().take(20).collect::<Vec<_>>(),
    }))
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
