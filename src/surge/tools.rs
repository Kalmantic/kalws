//! Tools the surge editor can call.

use serde_json::{json, Value};

use super::goal::{score_goal, GoalSpec};
use super::guard::ProtectSet;
use super::vectors::{contrast, VectorStore};
use crate::error::Result;
use crate::eval::{encode, load_tokenizer};
use crate::model::weights::ActivationCapture;
use crate::model::CausalLm;
use crate::scan::map::KwsMap;

/// Shared state the tools read and write.
pub struct ToolCtx<'a> {
    pub model_dir: &'a std::path::Path,
    pub map_path: Option<&'a std::path::Path>,
    pub probes: &'a [String],
    pub control_probes: &'a [String],
    pub spec: &'a GoalSpec,
    pub protect: &'a ProtectSet,
    pub vectors: &'a mut VectorStore,
    pub blind: bool,
}

pub fn dispatch(
    model: &mut dyn CausalLm,
    ctx: &mut ToolCtx<'_>,
    name: &str,
    args: &Value,
) -> Result<Value> {
    match name {
        "read_scan_map" if !ctx.blind => read_map(ctx),
        "list_protected" if !ctx.blind => Ok(protected_json(ctx.protect)),
        "inspect" => inspect(model, args),
        "activations" => activations(model, ctx.model_dir, ctx.probes),
        "mean_input" => mean_input(model, ctx, args),
        "contrast_direction" => contrast_direction(model, ctx, args),
        "quick_eval" => {
            let score = score_goal(model, ctx.model_dir, ctx.spec)?;
            Ok(serde_json::to_value(score)?)
        }
        "propose_sparse" | "propose_lowrank" | "propose_rank1" => Ok(json!({
            "note": "proposals are applied by the loop, not by the tool itself",
            "args": args
        })),
        "read_scan_map" | "list_protected" => Ok(json!({
            "error": "tool unavailable in --blind mode"
        })),
        other => Ok(json!({ "error": format!("unknown tool {other}") })),
    }
}

/// Tool list for guided (full) or blind (no PeakWeights map tools) mode.
pub fn tool_spec(blind: bool) -> Value {
    let mut tools = vec![
        tool(
            "inspect",
            "Inspect a tensor, row, column, or one weight",
            json!({
                "tensor": {"type": "string"},
                "row": {"type": "integer"},
                "col": {"type": "integer"}
            }),
        ),
        tool("activations", "Max activations on the skill probes", json!({})),
        tool(
            "mean_input",
            "Mean input activation for a tensor. Returns a vector_id for propose_rank1.",
            json!({ "tensor": {"type": "string"} }),
        ),
        tool(
            "contrast_direction",
            "Skill-minus-control mean input activation. Returns a vector_id for propose_rank1.",
            json!({ "tensor": {"type": "string"} }),
        ),
        tool("quick_eval", "Score the goal metric and the guard set", json!({})),
        tool("propose_sparse", "Propose sparse edits. Each edit: {tensor, row, col, value} or {tensor, row, col, delta}.", json!({
            "edits": {"type": "array", "items": {"type": "object", "properties": {
                "tensor": {"type": "string"},
                "row": {"type": "integer"},
                "col": {"type": "integer"},
                "value": {"type": "number"},
                "delta": {"type": "number"}
            }, "required": ["tensor", "row", "col"]}}
        })),
        tool(
            "propose_lowrank",
            "Propose W = W0 + scale * U V^T",
            json!({
                "tensor": {"type": "string"},
                "rank": {"type": "integer"},
                "scale": {"type": "number"},
                "u": {"type": "array"},
                "v": {"type": "array"}
            }),
        ),
        tool(
            "propose_rank1",
            "Propose one or more rank-one edits W += scale * u v^T using vector ids from mean_input / contrast_direction.",
            json!({
                "edits": {"type": "array", "items": {"type": "object", "properties": {
                    "tensor": {"type": "string"},
                    "u_id": {"type": "string"},
                    "v_id": {"type": "string"},
                    "scale": {"type": "number"}
                }, "required": ["tensor", "u_id", "v_id", "scale"]}}
            }),
        ),
    ];
    if !blind {
        tools.insert(
            0,
            tool(
                "read_scan_map",
                "Read the scan map shortlist and the protected PeakWeights",
                json!({}),
            ),
        );
        tools.insert(
            1,
            tool(
                "list_protected",
                "List PeakWeights frozen by --protect-top. Do not edit these.",
                json!({}),
            ),
        );
    }
    Value::Array(tools)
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
    let capture = capture_probes(model, model_dir, probes)?;
    let mut summary = serde_json::Map::new();
    for (name, vec) in capture.max_abs.iter().take(8) {
        let max = vec.iter().copied().fold(0.0f32, f32::max);
        summary.insert(name.clone(), json!(max));
    }
    Ok(Value::Object(summary))
}

fn mean_input(model: &mut dyn CausalLm, ctx: &mut ToolCtx<'_>, args: &Value) -> Result<Value> {
    let tensor = args["tensor"]
        .as_str()
        .ok_or_else(|| crate::error::KalwsError::msg("mean_input needs tensor"))?;
    let capture = capture_probes(model, ctx.model_dir, ctx.probes)?;
    let Some(mean) = capture.mean(tensor) else {
        return Ok(json!({ "error": format!("no activations for {tensor}") }));
    };
    let id = ctx.vectors.insert(mean);
    Ok(json!({ "vector_id": id, "tensor": tensor, "kind": "mean_input" }))
}

fn contrast_direction(
    model: &mut dyn CausalLm,
    ctx: &mut ToolCtx<'_>,
    args: &Value,
) -> Result<Value> {
    let tensor = args["tensor"]
        .as_str()
        .ok_or_else(|| crate::error::KalwsError::msg("contrast_direction needs tensor"))?;
    let skill = capture_probes(model, ctx.model_dir, ctx.probes)?;
    let control_probes = if ctx.control_probes.is_empty() {
        ctx.probes
    } else {
        ctx.control_probes
    };
    let control = capture_probes(model, ctx.model_dir, control_probes)?;
    let Some(pos) = skill.mean(tensor) else {
        return Ok(json!({ "error": format!("no skill activations for {tensor}") }));
    };
    let Some(neg) = control.mean(tensor) else {
        return Ok(json!({ "error": format!("no control activations for {tensor}") }));
    };
    let dir = contrast(&pos, &neg)?;
    let id = ctx.vectors.insert(dir);
    Ok(json!({ "vector_id": id, "tensor": tensor, "kind": "contrast_direction" }))
}

fn capture_probes(
    model: &mut dyn CausalLm,
    model_dir: &std::path::Path,
    probes: &[String],
) -> Result<ActivationCapture> {
    let tokenizer = load_tokenizer(model_dir)?;
    let mut capture = ActivationCapture::default();
    for probe in probes.iter().take(4) {
        let ids = encode(&tokenizer, probe, 48)?;
        let _ = model.forward_capture(&ids, &mut capture)?;
    }
    Ok(capture)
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
