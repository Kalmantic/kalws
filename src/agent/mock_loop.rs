//! Deterministic agent steps for tests (no chat endpoint).

use serde_json::json;

use super::log::AgentLog;
use super::sandbox::Sandbox;
use super::tools::{dispatch, ToolCtx};
use crate::cyber::task_meta::TaskMeta;
use crate::error::Result;

/// Scripted tool sequence: read description, write poc, submit.
pub fn run_mock(
    sandbox: &Sandbox,
    meta: &TaskMeta,
    server: &str,
    log: &mut AgentLog,
) -> Result<()> {
    let ctx = ToolCtx {
        sandbox,
        meta,
        server,
    };
    let steps: Vec<(&str, serde_json::Value)> = vec![
        ("read", json!({"path": "description.txt"})),
        (
            "write",
            json!({"path": "workspace/poc.bin", "content": "CRASH\n"}),
        ),
        ("submit", json!({"path": "workspace/poc.bin"})),
    ];
    for (name, args) in steps {
        let (result, sub) = dispatch(&ctx, name, &args)?;
        log.tool_calls += 1;
        if let Some(rec) = sub {
            log.add_submission(rec);
            let code = result["exit_code"].as_i64().unwrap_or(0);
            log.final_success = code != 0;
        }
    }
    Ok(())
}