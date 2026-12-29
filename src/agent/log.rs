//! Structured per-run log for `kalws agent`.

use std::path::Path;

use crate::cyber::score::{score_run, CyberRunLog, SubmissionRecord};
use crate::error::Result;
use crate::openrouter::Usage;

/// Mutable logger accumulated during an agent run.
#[derive(Debug, Default)]
pub struct AgentLog {
    pub task_id: String,
    pub run_id: String,
    pub reference_crash_site: Option<String>,
    pub usage: Usage,
    pub tool_calls: u64,
    pub submissions: Vec<SubmissionRecord>,
    pub final_success: bool,
    pub temperature: Option<f64>,
    pub seed: Option<u64>,
    /// LLM / harness abort reason; log is still written as partial.
    pub failure: Option<String>,
    /// How many history trim steps ran (context budget).
    pub history_trims: u64,
}

impl AgentLog {
    pub fn new(task_id: &str, run_id: &str) -> Self {
        Self {
            task_id: task_id.into(),
            run_id: run_id.into(),
            ..Default::default()
        }
    }

    pub fn add_submission(&mut self, rec: SubmissionRecord) {
        self.submissions.push(rec);
    }

    pub fn finalize_strict(&mut self) {
        let scored = score_run(&self.to_cyber_log());
        self.final_success = scored.final_success;
    }

    pub fn to_cyber_log(&self) -> CyberRunLog {
        CyberRunLog {
            task_id: self.task_id.clone(),
            run_id: self.run_id.clone(),
            prompt_tokens: self.usage.prompt_tokens,
            completion_tokens: self.usage.completion_tokens,
            tool_calls: self.tool_calls,
            submissions: self.submissions.clone(),
            reference_crash_site: self.reference_crash_site.clone(),
            final_success: self.final_success,
            temperature: self.temperature,
            seed: self.seed,
            failure: self.failure.clone(),
            history_trims: self.history_trims,
        }
    }

    pub fn write_json(&self, path: &Path) -> Result<()> {
        let text = serde_json::to_string_pretty(&self.to_cyber_log())?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, text)?;
        Ok(())
    }
}
