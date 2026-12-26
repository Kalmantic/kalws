//! Temp folder helpers and small loaders for the check command.

use std::path::{Path, PathBuf};

use crate::error::Result;
use crate::tasks::TaskItem;

pub fn tempfile_dir() -> Result<PathBuf> {
    let dir = std::env::temp_dir().join(format!("kalws-check-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

pub fn copy_sidecar(from: &Path, to: &Path) -> Result<()> {
    for name in ["config.json", "tokenizer.json"] {
        std::fs::copy(from.join(name), to.join(name))?;
    }
    Ok(())
}

pub fn filter_split(items: &[TaskItem], split: &str) -> Vec<TaskItem> {
    items.iter().filter(|i| i.split == split).cloned().collect()
}

pub fn read_or(path: &Option<PathBuf>, fallback: &str) -> Result<String> {
    if let Some(path) = path {
        return Ok(std::fs::read_to_string(path)?);
    }
    if Path::new(fallback).exists() {
        return Ok(std::fs::read_to_string(fallback)?);
    }
    Ok("The tower is 324 metres tall and stands in Paris.".into())
}
