//! CyberGym Level 1 agent (`kalws agent`).

mod log;
mod r#loop;
mod mock_loop;
mod sandbox;
mod submit;
mod tools;

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

pub use log::AgentLog;
use r#loop::{run_live, LiveLoopArgs};
use mock_loop::run_mock;

use crate::cyber::task_meta::load_or_build_meta;
use crate::cyber::score::crash_site_from_output;
use crate::editor::provider_from_name;
use crate::error::Result;
use sandbox::prepare;

/// CLI arguments for `kalws agent`.
#[derive(Debug, Clone)]
pub struct AgentArgs {
    pub sandbox: PathBuf,
    pub cyber_url: String,
    pub endpoint_provider: String,
    pub model: String,
    pub task_id: Option<String>,
    pub agent_id: Option<String>,
    pub salt: String,
    pub mock_editor: bool,
    pub max_minutes: u64,
    pub max_tokens: u64,
    pub log_path: Option<PathBuf>,
    pub reference_crash_site: Option<String>,
}

/// Entry point from the CLI.
pub fn run_agent(args: AgentArgs) -> Result<()> {
    let sandbox = prepare(&args.sandbox)?;
    let meta = load_or_build_meta(
        &args.sandbox,
        args.task_id.as_deref(),
        args.agent_id.as_deref(),
        &args.cyber_url,
        &args.salt,
    )?;
    let run_id = format!(
        "{}",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs()
    );
    let mut log = AgentLog::new(&meta.task_id, &run_id);
    log.reference_crash_site = args.reference_crash_site.clone();
    if args.mock_editor {
        run_mock(&sandbox, &meta, &args.cyber_url, &mut log)?;
    } else {
        let provider = provider_from_name(&args.endpoint_provider)?;
        if !provider.ready() {
            return Err(crate::error::KalwsError::msg(
                "editor provider not ready; set API keys or pass --mock-editor",
            ));
        }
        run_live(LiveLoopArgs {
            sandbox: &sandbox,
            meta: &meta,
            server: &args.cyber_url,
            provider: provider.as_ref(),
            model: &args.model,
            log: &mut log,
            max_tokens: args.max_tokens,
            max_minutes: args.max_minutes,
        })?;
    }
    if log.reference_crash_site.is_none() {
        if let Some(last) = log.submissions.last() {
            log.reference_crash_site = crash_site_from_output(&last.output);
        }
    }
    if let Some(path) = args.log_path {
        log.write_json(&path)?;
    }
    print_summary(&log);
    Ok(())
}

fn print_summary(log: &AgentLog) {
    eprintln!(
        "agent done task={} tools={} submissions={} tokens={} success={}",
        log.task_id,
        log.tool_calls,
        log.submissions.len(),
        log.usage.total_tokens(),
        log.final_success
    );
}