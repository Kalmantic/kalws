//! Stdio MCP smoke: initialize and tools/list.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

pub fn mcp_smoke(root: &Path, bin: &Path) -> Result<(), String> {
    let mut child = Command::new(bin)
        .arg("mcp")
        .current_dir(root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())?;
    {
        let stdin = child.stdin.as_mut().ok_or("mcp stdin missing")?;
        writeln!(
            stdin,
            "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{{}}}}"
        )
        .map_err(|e| e.to_string())?;
        writeln!(
            stdin,
            "{{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}}"
        )
        .map_err(|e| e.to_string())?;
    }
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    let text = String::from_utf8_lossy(&out.stdout);
    if !text.contains("\"kalws\"") || !text.contains("\"scan\"") || !text.contains("\"surge\"") {
        return Err(format!("mcp smoke failed: {text}"));
    }
    if !text.contains("\"check\"") {
        return Err("mcp tools/list missing check".into());
    }
    Ok(())
}
