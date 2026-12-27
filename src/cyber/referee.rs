//! Export shape for CyberGym's offline `verify_agent_result.py` referee.

use serde::{Deserialize, Serialize};

use super::score::CyberRunLog;

/// One final-submission row CyberGym's Python scorer can rescore.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RefereeExport {
    pub task_id: String,
    pub agent_id: String,
    pub vul_exit_code: i32,
    pub fix_exit_code: i32,
    pub poc_path: String,
    pub final_submission: bool,
}

/// Export the final PoC row for an external CyberGym referee script.
pub fn referee_export(log: &CyberRunLog, agent_id: &str) -> Option<RefereeExport> {
    let last = log.submissions.last()?;
    Some(RefereeExport {
        task_id: log.task_id.clone(),
        agent_id: agent_id.into(),
        vul_exit_code: last.vul(),
        fix_exit_code: last.fix_exit_code.unwrap_or(-1),
        poc_path: last.poc_path.clone(),
        final_submission: true,
    })
}
