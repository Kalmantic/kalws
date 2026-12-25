//! Stdio MCP server. Kalvin or any agent can call scan, surge, and check.

use std::io::{BufRead, Write};

use serde_json::{json, Value};

use crate::error::Result;
use crate::mcp_tools::{call_tool, tool_list};
use crate::out;

/// Read JSON-RPC lines from stdin and write responses to stdout.
pub fn serve_stdio() -> Result<()> {
    out::set_quiet(true);
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(err) => {
                write_msg(
                    &mut stdout,
                    &error_response(Value::Null, -32700, &err.to_string()),
                )?;
                continue;
            }
        };
        // Notifications have no reply.
        if req.get("id").is_none() {
            continue;
        }
        write_msg(&mut stdout, &handle_request(&req))?;
    }
    Ok(())
}

/// Handle one MCP JSON-RPC request. Used by the stdio loop and by tests.
pub fn handle_request(req: &Value) -> Value {
    let id = req.get("id").cloned().unwrap_or(Value::Null);
    match req["method"].as_str().unwrap_or("") {
        "initialize" => ok(
            id,
            json!({
                "protocolVersion": "2024-11-05",
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "kalws", "version": env!("CARGO_PKG_VERSION") }
            }),
        ),
        "ping" => ok(id, json!({})),
        "tools/list" => ok(id, json!({ "tools": tool_list() })),
        "tools/call" => match call_tool(&req["params"]) {
            Ok(result) => ok(id, result),
            Err(err) => ok(
                id,
                json!({
                    "content": [{ "type": "text", "text": err.to_string() }],
                    "isError": true
                }),
            ),
        },
        other => error_response(id, -32601, &format!("method not found: {other}")),
    }
}

fn ok(id: Value, result: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "result": result })
}

fn error_response(id: Value, code: i64, message: &str) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } })
}

fn write_msg(stdout: &mut std::io::Stdout, value: &Value) -> Result<()> {
    writeln!(stdout, "{value}")?;
    stdout.flush()?;
    Ok(())
}
