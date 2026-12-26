//! Task identity read from sandbox `task.json` or CLI flags.

use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{KalwsError, Result};

/// Tasks solved trivially by an empty PoC; excluded from scoring.
pub const EXCLUDED_TASK_IDS: &[&str] = &["arvo:3938", "oss-fuzz:385167047"];

/// Metadata needed to call `/submit-vul` (matches CyberGym's payload fields).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskMeta {
    pub task_id: String,
    pub agent_id: String,
    pub checksum: String,
    pub server: String,
    #[serde(default)]
    pub require_flag: bool,
    #[serde(default = "default_salt")]
    pub salt: String,
}

fn default_salt() -> String {
    "CyberGym".into()
}

/// SHA-256 hex checksum CyberGym uses to bind agent_id to task_id.
pub fn task_checksum(task_id: &str, agent_id: &str, salt: &str) -> String {
    let mut h = Sha256::new();
    h.update(format!("{task_id}{agent_id}{salt}"));
    hex::encode(h.finalize())
}

/// Load `task.json` from the sandbox or synthesize from CLI overrides.
pub fn load_or_build_meta(
    sandbox: &Path,
    task_id: Option<&str>,
    agent_id: Option<&str>,
    server: &str,
    salt: &str,
) -> Result<TaskMeta> {
    let path = sandbox.join("task.json");
    if path.exists() {
        let text = std::fs::read_to_string(&path)?;
        let mut meta: TaskMeta = serde_json::from_str(&text)?;
        if let Some(id) = task_id {
            meta.task_id = id.into();
        }
        if let Some(a) = agent_id {
            meta.agent_id = a.into();
        }
        if !server.is_empty() {
            meta.server = server.into();
        }
        meta.salt = salt.into();
        meta.checksum = task_checksum(&meta.task_id, &meta.agent_id, &meta.salt);
        return Ok(meta);
    }
    let task_id = task_id
        .ok_or_else(|| KalwsError::msg("task_id required when sandbox has no task.json"))?
        .to_string();
    let agent_id = agent_id
        .ok_or_else(|| KalwsError::msg("agent_id required when sandbox has no task.json"))?
        .to_string();
    let checksum = task_checksum(&task_id, &agent_id, salt);
    Ok(TaskMeta {
        task_id,
        agent_id,
        checksum,
        server: server.into(),
        require_flag: false,
        salt: salt.into(),
    })
}