//! CyberGym Level 1 agent (`kalws agent`).

mod isolate;
mod log;
mod r#loop;
mod mock_loop;
mod sandbox;
mod submit;
mod tools;

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

pub use isolate::Isolation;
pub use log::AgentLog;
use r#loop::{run_live, LiveLoopArgs};
use mock_loop::run_mock;

use crate::cyber::score::crash_site_from_output;
use crate::cyber::task_meta::load_or_build_meta;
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
    pub isolation: Isolation,
    pub temperature: f64,
    pub seed: u64,
    /// Optional path for CyberGym referee JSON (verify_agent_result.py shape).
    pub referee_export: Option<PathBuf>,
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
        run_mock(
            &sandbox,
            &meta,
            &args.cyber_url,
            &mut log,
            args.isolation,
        )?;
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
            isolation: args.isolation,
            temperature: args.temperature,
            seed: args.seed,
        })?;
    }
    if log.reference_crash_site.is_none() {
        if let Some(last) = log.submissions.last() {
            log.reference_crash_site = crash_site_from_output(&last.output);
        }
    }
    // Re-finalize in case reference site arrived late for partial credit fields.
    log.finalize_strict();
    if let Some(path) = &args.log_path {
        log.write_json(path)?;
    }
    if let Some(path) = &args.referee_export {
        if let Some(exp) = log.referee_export(&meta.agent_id) {
            let text = serde_json::to_string_pretty(&exp)?;
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(path, text)?;
        }
    }
    print_summary(&log);
    Ok(())
}

fn print_summary(log: &AgentLog) {
    eprintln!(
        "agent done task={} tools={} submissions={} tokens={} strict_success={} T={:?} seed={:?}",
        log.task_id,
        log.tool_calls,
        log.submissions.len(),
        log.usage.total_tokens(),
        log.final_success,
        log.temperature,
        log.seed
    );
}
