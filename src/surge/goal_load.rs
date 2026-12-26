//! Load the surge goal split, probes, and an optional dev-item cap.

use std::path::{Path, PathBuf};

use crate::error::Result;
use crate::tasks::{load_jsonl, load_task_dir, TaskItem};

pub fn load_skill_items(skill_eval: Option<&str>, max_dev_items: usize) -> Result<Vec<TaskItem>> {
    let mut items = load_skill_items_all(skill_eval)?;
    // A cap keeps each surge iteration cheap on a large GSM8K-style dev set.
    if max_dev_items > 0 && items.len() > max_dev_items {
        items.truncate(max_dev_items);
    }
    Ok(items)
}

fn load_skill_items_all(skill_eval: Option<&str>) -> Result<Vec<TaskItem>> {
    let Some(spec) = skill_eval else {
        return Ok(dev_items(&load_task_dir(Path::new("tasks"))?));
    };
    let path = PathBuf::from(spec);
    if path.exists() {
        let items = if path.is_dir() {
            load_task_dir(&path)?
        } else {
            load_jsonl(&path)?
        };
        return Ok(dev_items(&items));
    }
    let file = PathBuf::from(format!("tasks/{spec}.jsonl"));
    if file.exists() {
        return Ok(dev_items(&load_jsonl(&file)?));
    }
    Ok(Vec::new())
}

pub fn load_probes(skill_eval: Option<&str>) -> Result<Vec<String>> {
    if let Some(spec) = skill_eval {
        let probe = PathBuf::from(format!("probes/{spec}.txt"));
        if probe.exists() {
            return crate::eval::read_lines(&probe);
        }
    }
    if Path::new("probes/code.txt").exists() {
        return crate::eval::read_lines(Path::new("probes/code.txt"));
    }
    Ok(Vec::new())
}

fn dev_items(items: &[TaskItem]) -> Vec<TaskItem> {
    items
        .iter()
        .filter(|i| i.split == "dev" && i.task != "guard")
        .cloned()
        .collect()
}
