//! Goal and guard scores used by the surge accept/rollback rule.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::eval::{load_tokenizer, score_probes, score_text};
use crate::model::CausalLm;
use crate::tasks::{load_jsonl, load_task_dir, score_item, TaskItem};

/// One snapshot of the metrics surge cares about.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoalScore {
    /// Higher is better. Task accuracy, or negative probe PPL.
    pub goal: f64,
    pub guard_acc: f64,
    pub guard_ppl: f64,
    pub detail: String,
}

/// How the editor's goal is measured.
pub struct GoalSpec {
    pub skill_items: Vec<TaskItem>,
    pub guard_items: Vec<TaskItem>,
    pub probes: Vec<String>,
    pub guard_text: String,
    pub max_eval_tokens: usize,
}

impl GoalSpec {
    pub fn load(skill_eval: Option<&str>, max_eval_tokens: usize) -> Result<Self> {
        let skill_items = load_skill_items(skill_eval)?;
        let guard_items = if Path::new("tasks/guard.jsonl").exists() {
            load_jsonl(Path::new("tasks/guard.jsonl"))?
        } else {
            Vec::new()
        };
        let probes = load_probes(skill_eval)?;
        let guard_text = std::fs::read_to_string("eval/pride_dev.txt").unwrap_or_else(|_| {
            "The capital of France is Paris. Water freezes at 0 Celsius.".into()
        });
        Ok(Self {
            skill_items,
            guard_items,
            probes,
            guard_text,
            max_eval_tokens,
        })
    }
}

/// Score the live model on the goal split and the guard set.
pub fn score_goal(
    model: &mut dyn CausalLm,
    model_dir: &Path,
    spec: &GoalSpec,
) -> Result<GoalScore> {
    let tokenizer = load_tokenizer(model_dir)?;
    let guard_ppl = score_text(
        model,
        &tokenizer,
        &spec.guard_text,
        spec.max_eval_tokens,
    )?
    .ppl;
    let guard_acc = accuracy(model, model_dir, &spec.guard_items, spec.max_eval_tokens)?;
    if !spec.skill_items.is_empty() {
        let goal = accuracy(model, model_dir, &spec.skill_items, spec.max_eval_tokens)?;
        return Ok(GoalScore {
            goal,
            guard_acc,
            guard_ppl,
            detail: format!("skill_acc={goal:.4} guard_acc={guard_acc:.4} guard_ppl={guard_ppl:.4}"),
        });
    }
    let probe = if spec.probes.is_empty() {
        score_text(model, &tokenizer, &spec.guard_text, spec.max_eval_tokens)?
    } else {
        score_probes(model, &tokenizer, &spec.probes, spec.max_eval_tokens.min(64))?
    };
    // Lower probe PPL is better, so the goal metric is the negative PPL.
    Ok(GoalScore {
        goal: -probe.ppl,
        guard_acc,
        guard_ppl,
        detail: format!(
            "probe_ppl={:.4} guard_acc={guard_acc:.4} guard_ppl={guard_ppl:.4}",
            probe.ppl
        ),
    })
}

/// Accept only if the goal improves and the guard set does not regress.
pub fn accept(before: &GoalScore, after: &GoalScore) -> (bool, String) {
    if after.goal <= before.goal {
        return (
            false,
            format!("goal did not improve ({:.6} -> {:.6})", before.goal, after.goal),
        );
    }
    if after.guard_acc + 1e-12 < before.guard_acc {
        return (
            false,
            format!(
                "guard accuracy dropped ({:.4} -> {:.4})",
                before.guard_acc, after.guard_acc
            ),
        );
    }
    (true, "goal improved and guard held".into())
}

fn accuracy(
    model: &mut dyn CausalLm,
    model_dir: &Path,
    items: &[TaskItem],
    max_tokens: usize,
) -> Result<f64> {
    if items.is_empty() {
        return Ok(1.0);
    }
    let mut ok = 0usize;
    for item in items {
        if score_item(model, model_dir, item, max_tokens)?.correct {
            ok += 1;
        }
    }
    Ok(ok as f64 / items.len() as f64)
}

fn load_skill_items(skill_eval: Option<&str>) -> Result<Vec<TaskItem>> {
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

fn load_probes(skill_eval: Option<&str>) -> Result<Vec<String>> {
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
