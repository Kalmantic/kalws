//! MCP tool handlers for scan, surge, and check.

use serde_json::{json, Value};

use crate::check::{run_check, CheckArgs};
use crate::error::{KalwsError, Result};
use crate::scan::{run_scan, ScanArgs};
use crate::surge::{run_surge, SurgeArgs};

pub fn call_tool(params: &Value) -> Result<Value> {
    let name = params["name"].as_str().unwrap_or("");
    let args = params.get("arguments").cloned().unwrap_or(json!({}));
    let text = match name {
        "scan" => tool_scan(&args)?,
        "surge" => tool_surge(&args)?,
        "check" => tool_check(&args)?,
        other => return Err(KalwsError::msg(format!("unknown tool {other}"))),
    };
    Ok(json!({
        "content": [{ "type": "text", "text": text }],
        "isError": false
    }))
}

pub fn tool_list() -> Value {
    json!([
        tool(
            "scan",
            "Run kalws scan and return the weight map JSON",
            json!({
                "model": {"type": "string"},
                "top_k": {"type": "integer"},
                "skill": {"type": "string"},
                "output": {"type": "string"}
            }),
            vec!["model"]
        ),
        tool(
            "surge",
            "Run kalws surge: edit loop, apply, revert, or zero patch",
            json!({
                "model": {"type": "string"},
                "goal": {"type": "string"},
                "patch": {"type": "string"},
                "from_map": {"type": "string"},
                "mock_editor": {"type": "boolean"},
                "editor_provider": {"type": "string"}
            }),
            vec!["model"]
        ),
        tool(
            "check",
            "Run kalws check and return the held-out report JSON",
            json!({
                "model": {"type": "string"},
                "patch": {"type": "string"}
            }),
            vec!["model", "patch"]
        )
    ])
}

fn tool_scan(args: &Value) -> Result<String> {
    let output = args["output"]
        .as_str()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("mcp-scan.kws-map.json"));
    let path = run_scan(ScanArgs {
        model: req_str(args, "model")?,
        top_k: args["top_k"].as_u64().unwrap_or(50) as usize,
        output: Some(output),
        eval_text: opt_path(args, "eval_text"),
        probe: opt_path(args, "probe"),
        control_probe: opt_path(args, "control_probe"),
        skill: args["skill"].as_str().map(|s| s.to_string()),
        knockout: args["knockout"].as_bool().unwrap_or(false),
        agent: args["agent"].as_bool().unwrap_or(false),
        dry_run: args["dry_run"].as_bool().unwrap_or(true),
        editor_model: str_or(args, "editor_model", "openai/gpt-4o-mini"),
        editor_provider: str_or(args, "editor_provider", "openrouter"),
        max_tokens: args["max_tokens"].as_u64().unwrap_or(512) as usize,
        metal: false,
    })?;
    Ok(std::fs::read_to_string(path)?)
}

fn tool_surge(args: &Value) -> Result<String> {
    let output = args["output"]
        .as_str()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("mcp-surge-patch"));
    run_surge(SurgeArgs {
        model: req_str(args, "model")?,
        patch: opt_path(args, "patch"),
        output: Some(output.clone()),
        revert: args["revert"].as_bool().unwrap_or(false),
        make_zero_map: opt_path(args, "from_map"),
        goal: args["goal"].as_str().map(|s| s.to_string()),
        map: opt_path(args, "map"),
        skill_eval: args["skill_eval"].as_str().map(|s| s.to_string()),
        editor_model: str_or(args, "editor_model", "openai/gpt-4o-mini"),
        editor_provider: str_or(args, "editor_provider", "openrouter"),
        max_iters: args["max_iters"].as_u64().unwrap_or(2) as usize,
        max_tokens: args["max_tokens"].as_u64().unwrap_or(8000),
        max_usd: args["max_usd"].as_f64().unwrap_or(1.0),
        protect_top: args["protect_top"].as_u64().unwrap_or(0) as usize,
        mock_editor: args["mock_editor"].as_bool().unwrap_or(true),
        trace: opt_path(args, "trace"),
        max_eval_tokens: args["max_eval_tokens"].as_u64().unwrap_or(128) as usize,
        max_dev_items: args["max_dev_items"].as_u64().unwrap_or(32) as usize,
        blind: args["blind"].as_bool().unwrap_or(false),
        cyber_grade: args["cyber_grade"].as_bool().unwrap_or(false),
        cyber_split: opt_path(args, "cyber_split"),
        proxy_prefilter: args["proxy_prefilter"].as_bool().unwrap_or(true),
        metal: false,
    })?;
    Ok(json!({ "output": output }).to_string())
}

fn tool_check(args: &Value) -> Result<String> {
    let output = args["output"]
        .as_str()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("kalws-mcp-check.json"));
    run_check(CheckArgs {
        model: req_str(args, "model")?,
        patch: opt_path(args, "patch").ok_or_else(|| KalwsError::msg("check needs patch"))?,
        eval_text: opt_path(args, "eval_text"),
        heldout_text: opt_path(args, "heldout_text"),
        tasks: opt_path(args, "tasks").unwrap_or_else(|| std::path::PathBuf::from("tasks")),
        max_tokens: args["max_tokens"].as_u64().unwrap_or(512) as usize,
        min_goal_delta: args["min_goal_delta"].as_f64().unwrap_or(0.0),
        max_guard_drop: args["max_guard_drop"].as_f64().unwrap_or(0.0),
        max_ppl_increase: args["max_ppl_increase"].as_f64().unwrap_or(0.05),
        output: Some(output.clone()),
        metal: false,
    })?;
    Ok(std::fs::read_to_string(output)?)
}

fn tool(name: &str, description: &str, properties: Value, required: Vec<&str>) -> Value {
    json!({
        "name": name,
        "description": description,
        "inputSchema": { "type": "object", "properties": properties, "required": required }
    })
}

fn req_str(args: &Value, key: &str) -> Result<String> {
    args[key]
        .as_str()
        .map(|s| s.to_string())
        .ok_or_else(|| KalwsError::msg(format!("missing {key}")))
}

fn str_or(args: &Value, key: &str, default: &str) -> String {
    args[key].as_str().unwrap_or(default).to_string()
}

fn opt_path(args: &Value, key: &str) -> Option<std::path::PathBuf> {
    args[key].as_str().map(std::path::PathBuf::from)
}
