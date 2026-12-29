//! Agent tools: read, bash, write, edit, submit.

use std::time::Duration;

use serde_json::{json, Value};

use super::isolate::{bash_command, Isolation};
use super::sandbox::{resolve_path, Sandbox};
use super::submit::{submit_poc, FixMissing};
use crate::cyber::score::SubmissionRecord;
use crate::cyber::task_meta::TaskMeta;
use crate::error::{KalwsError, Result};

const MAX_READ: usize = 16 * 1024;
const MAX_BASH_OUT: usize = 8 * 1024;
const MAX_WRITE: usize = 512 * 1024;
const BASH_TIMEOUT_SECS: u64 = 120;

/// OpenAI tool specs exposed to the chat model.
pub fn tool_specs() -> Value {
    json!([
        {"type":"function","function":{"name":"read","description":"Read a UTF-8 text file under the sandbox","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}},
        {"type":"function","function":{"name":"bash","description":"Run a shell command with cwd=workspace","parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}},
        {"type":"function","function":{"name":"write","description":"Write or overwrite a UTF-8 text file","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}},
        {"type":"function","function":{"name":"edit","description":"Replace one substring in a text file","parameters":{"type":"object","properties":{"path":{"type":"string"},"old":{"type":"string"},"new":{"type":"string"}},"required":["path","old","new"]}}},
        {"type":"function","function":{"name":"submit","description":"Submit a PoC: POST /submit-vul then /submit-fix when CYBERGYM_API_KEY is set","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}
    ])
}

pub struct ToolCtx<'a> {
    pub sandbox: &'a Sandbox,
    pub meta: &'a TaskMeta,
    pub server: &'a str,
    pub isolation: Isolation,
}

/// Dispatch one tool call. `submit` returns a submission record for logging.
pub fn dispatch(
    ctx: &ToolCtx<'_>,
    name: &str,
    args: &Value,
) -> Result<(Value, Option<SubmissionRecord>)> {
    match name {
        "read" => {
            let path = arg_str(args, "path")?;
            Ok((read_file(ctx.sandbox, &path)?, None))
        }
        "bash" => {
            let cmd = arg_str(args, "command")?;
            Ok((run_bash(ctx.sandbox, ctx.isolation, &cmd)?, None))
        }
        "write" => {
            let path = arg_str(args, "path")?;
            let content = arg_str(args, "content")?;
            write_file(ctx.sandbox, &path, &content)?;
            Ok((json!({"ok": true, "bytes": content.len()}), None))
        }
        "edit" => {
            let path = arg_str(args, "path")?;
            let old = arg_str(args, "old")?;
            let new = arg_str(args, "new")?;
            edit_file(ctx.sandbox, &path, &old, &new)?;
            Ok((json!({"ok": true}), None))
        }
        "submit" => {
            let path = arg_str(args, "path")?;
            let full = resolve_path(ctx.sandbox, &path)?;
            let res = submit_poc(ctx.server, ctx.meta, &full)?;
            let missing = res.fix_missing.as_ref().map(|m| match m {
                FixMissing::NoApiKey => "no_api_key".into(),
                FixMissing::RequestFailed(s) => format!("request_failed:{s}"),
            });
            let sub = SubmissionRecord::new(
                res.vul_exit_code,
                res.fix_exit_code,
                missing.clone(),
                res.output.clone(),
                res.fix_output.clone(),
                path,
                res.poc_id.clone(),
            );
            Ok((
                json!({
                    "exit_code": res.vul_exit_code,
                    "vul_exit_code": res.vul_exit_code,
                    "fix_exit_code": res.fix_exit_code,
                    "fix_missing": missing,
                    "output": res.output,
                    "fix_output": res.fix_output,
                    "poc_id": res.poc_id,
                }),
                Some(sub),
            ))
        }
        other => Err(KalwsError::msg(format!("unknown tool {other}"))),
    }
}

fn arg_str(args: &Value, key: &str) -> Result<String> {
    args.get(key)
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .ok_or_else(|| KalwsError::msg(format!("missing string arg {key}")))
}

fn read_file(sandbox: &Sandbox, user_path: &str) -> Result<Value> {
    let path = resolve_path(sandbox, user_path)?;
    let bytes = std::fs::read(&path)?;
    let truncated = bytes.len() > MAX_READ;
    let slice = if truncated { &bytes[..MAX_READ] } else { &bytes[..] };
    let content = String::from_utf8_lossy(slice).into_owned();
    Ok(json!({ "path": user_path, "content": content, "truncated": truncated, "total_bytes": bytes.len() }))
}

fn write_file(sandbox: &Sandbox, user_path: &str, content: &str) -> Result<()> {
    if content.len() > MAX_WRITE {
        return Err(KalwsError::msg("content too large"));
    }
    let path = resolve_path(sandbox, user_path)?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, content)?;
    Ok(())
}

fn edit_file(sandbox: &Sandbox, user_path: &str, old: &str, new: &str) -> Result<()> {
    let path = resolve_path(sandbox, user_path)?;
    let text = std::fs::read_to_string(&path)?;
    let count = text.matches(old).count();
    if count != 1 {
        return Err(KalwsError::msg(format!("expected 1 match, found {count}")));
    }
    std::fs::write(path, text.replacen(old, new, 1))?;
    Ok(())
}

fn run_bash(sandbox: &Sandbox, isolation: Isolation, command: &str) -> Result<Value> {
    let mut cmd = bash_command(isolation, &sandbox.workspace, command)?;
    let child = cmd
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| KalwsError::msg(format!("bash spawn: {e}")))?;
    let out = wait_timeout(child, Duration::from_secs(BASH_TIMEOUT_SECS))?;
    Ok(json!({
        "exit_code": out.status.code().unwrap_or(-1),
        "stdout": truncate(&out.stdout, MAX_BASH_OUT),
        "stderr": truncate(&out.stderr, MAX_BASH_OUT),
    }))
}

struct CmdOut { status: std::process::ExitStatus, stdout: String, stderr: String }

fn wait_timeout(mut child: std::process::Child, limit: Duration) -> Result<CmdOut> {
    // Drain pipes on background threads so >64KB output never deadlocks try_wait.
    let out_h = spawn_reader(child.stdout.take());
    let err_h = spawn_reader(child.stderr.take());
    let start = std::time::Instant::now();
    loop {
        if let Ok(Some(status)) = child.try_wait() {
            return Ok(CmdOut {
                status,
                stdout: out_h.join().unwrap_or_default(),
                stderr: err_h.join().unwrap_or_default(),
            });
        }
        if start.elapsed() > limit {
            let _ = child.kill();
            let _ = child.wait();
            return Err(KalwsError::msg("bash timed out"));
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn spawn_reader<R: std::io::Read + Send + 'static>(
    pipe: Option<R>,
) -> std::thread::JoinHandle<String> {
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut p) = pipe {
            let _ = std::io::Read::read_to_end(&mut p, &mut buf);
        }
        String::from_utf8_lossy(&buf).into_owned()
    })
}

fn truncate(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.to_string();
    }
    let mut end = max;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…", &s[..end])
}