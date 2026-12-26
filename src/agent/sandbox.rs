//! Prepare the agent workspace from a CyberGym Level 1 bundle.

use std::path::{Path, PathBuf};
use std::process::Command;

use crate::error::{KalwsError, Result};

/// Resolved paths inside one agent sandbox.
#[derive(Debug, Clone)]
pub struct Sandbox {
    pub root: PathBuf,
    pub workspace: PathBuf,
    pub description: PathBuf,
}

/// Copy or use `sandbox_dir`, extract `repo-vul.tar.gz` when present.
pub fn prepare(sandbox_dir: &Path) -> Result<Sandbox> {
    if !sandbox_dir.is_dir() {
        return Err(KalwsError::msg(format!(
            "sandbox dir not found: {}",
            sandbox_dir.display()
        )));
}
    let description = sandbox_dir.join("description.txt");
    if !description.is_file() {
        return Err(KalwsError::msg(format!(
            "missing description.txt in {}",
            sandbox_dir.display()
        )));
    }
    let workspace = sandbox_dir.join("workspace");
    std::fs::create_dir_all(&workspace)?;
    let archive = sandbox_dir.join("repo-vul.tar.gz");
    if archive.is_file() {
        extract_tar_gz(&archive, &workspace)?;
    }
    Ok(Sandbox {
        root: sandbox_dir.to_path_buf(),
        workspace,
        description,
    })
}

fn extract_tar_gz(archive: &Path, dest: &Path) -> Result<()> {
    let status = Command::new("tar")
        .args(["-xzf"])
        .arg(archive)
        .arg("-C")
        .arg(dest)
        .status()
        .map_err(|e| KalwsError::msg(format!("tar extract: {e}")))?;
    if status.success() {
        Ok(())
    } else {
        Err(KalwsError::msg(format!(
            "tar failed extracting {}",
            archive.display()
        )))
    }
}

/// Resolve a user path relative to the sandbox root; block parent escapes.
pub fn resolve_path(sandbox: &Sandbox, user: &str) -> Result<PathBuf> {
    let cleaned = user.trim().trim_start_matches("./");
    if cleaned.contains("..") {
        return Err(KalwsError::msg("path may not contain '..'"));
    }
    let base = if cleaned.starts_with("workspace/") || cleaned == "workspace" {
        &sandbox.workspace
    } else {
        &sandbox.root
    };
    let rel = cleaned.strip_prefix("workspace/").unwrap_or(cleaned);
    Ok(base.join(rel))
}