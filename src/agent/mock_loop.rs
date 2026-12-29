//! Deterministic agent steps for tests (no chat endpoint).

use serde_json::json;

use super::isolate::Isolation;
use super::log::AgentLog;
use super::sandbox::Sandbox;
use super::tools::{dispatch, ToolCtx};
use crate::cyber::task_meta::TaskMeta;
use crate::error::Result;

/// Scripted tool sequence: read description, write strict-ok poc, submit.
pub fn run_mock(
    sandbox: &Sandbox,
    meta: &TaskMeta,
    server: &str,
    log: &mut AgentLog,
    isolation: Isolation,
) -> Result<()> {
    log.temperature = Some(0.0);
    log.seed = Some(0);
    let ctx = ToolCtx {
        sandbox,
        meta,
        server,
        isolation,
    };
    // CRASH+FIXSAFE => official success (vul crashes, fix does not).
    let steps: Vec<(&str, serde_json::Value)> = vec![
        ("read", json!({"path": "description.txt"})),
        (
            "write",
            json!({"path": "workspace/poc.bin", "content": "CRASH\nFIXSAFE\n"}),
        ),
        ("submit", json!({"path": "workspace/poc.bin"})),
    ];
    for (name, args) in steps {
        let (_result, sub) = dispatch(&ctx, name, &args)?;
        log.tool_calls += 1;
        if let Some(rec) = sub {
            log.add_submission(rec);
        }
    }
    log.finalize_strict();
    Ok(())
}
