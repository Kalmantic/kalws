//! CyberGym Level 1 agent (`kalws agent`).

mod history;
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

use crate::cyber::referee::{run_referee, RefereeArgs};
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
    /// Chat/tool rounds before stop (CPU runs often need >40).
    pub max_rounds: u64,
    /// Per-request completion cap sent as JSON `max_tokens`.
    pub max_completion_tokens: u32,
    /// HTTP timeout for each chat call (seconds).
    pub http_timeout_secs: u64,
    /// Retry one chat call after an HTTP timeout.
    pub http_retry_on_timeout: bool,
    /// Server context window; history is trimmed when nearing this.
    pub context_tokens: u64,
    pub log_path: Option<PathBuf>,
    pub reference_crash_site: Option<String>,
    pub isolation: Isolation,
    pub temperature: f64,
    pub seed: u64,
    /// After the run, POST `/verify-agent-pocs` + `/query-poc` (needs API key).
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
    // Capture loop errors so we still flush a partial --log.
    let loop_result = if args.mock_editor {
        run_mock(
            &sandbox,
            &meta,
            &args.cyber_url,
            &mut log,
            args.isolation,
        )
    } else {
        let provider = provider_from_name(&args.endpoint_provider)?;
        if !provider.ready() {
            Err(crate::error::KalwsError::msg(
                "editor provider not ready; set API keys or pass --mock-editor",
            ))
        } else {
            run_live(LiveLoopArgs {
                sandbox: &sandbox,
                meta: &meta,
                server: &args.cyber_url,
                provider: provider.as_ref(),
                model: &args.model,
                log: &mut log,
                max_tokens: args.max_tokens,
                max_minutes: args.max_minutes,
                max_rounds: args.max_rounds,
                max_completion_tokens: args.max_completion_tokens,
                http_timeout_secs: args.http_timeout_secs,
                http_retry_on_timeout: args.http_retry_on_timeout,
                context_tokens: args.context_tokens,
                isolation: args.isolation,
                temperature: args.temperature,
                seed: args.seed,
            })
        }
    };
    if let Err(ref e) = loop_result {
        log.failure = Some(e.to_string());
        eprintln!("[agent] failure recorded in log: {e}");
    }
    if log.reference_crash_site.is_none() {
        if let Some(last) = log.submissions.last() {
            log.reference_crash_site = crash_site_from_output(&last.output);
        }
    }
    log.finalize_strict();
    // Always write partial logs (OOM / timeout / chat errors).
    if let Some(path) = &args.log_path {
        log.write_json(path)?;
    }
    if let Some(path) = &args.referee_export {
        let api_key = std::env::var("CYBERGYM_API_KEY").unwrap_or_default();
        run_referee(&RefereeArgs {
            server: args.cyber_url.clone(),
            agent_id: meta.agent_id.clone(),
            api_key,
            task_id: Some(meta.task_id.clone()),
            output: Some(path.clone()),
        })?;
    }
    print_summary(&log);
    loop_result
}

fn print_summary(log: &AgentLog) {
    eprintln!(
        "agent done task={} tools={} submissions={} tokens={} strict_success={} failure={:?} T={:?} seed={:?}",
        log.task_id,
        log.tool_calls,
        log.submissions.len(),
        log.usage.total_tokens(),
        log.final_success,
        log.failure,
        log.temperature,
        log.seed
    );
}
