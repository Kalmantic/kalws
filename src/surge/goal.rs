//! Goal and guard scores used by the surge accept/rollback rule.

use std::path::Path;

use serde::{Deserialize, Serialize};

use super::goal_load::{load_probes, load_skill_items};
use super::goal_nll::answer_nll;
use crate::error::Result;
use crate::eval::{load_tokenizer, score_probes, score_text};
use crate::model::CausalLm;
use crate::tasks::{score_item, TaskItem};

/// One snapshot of the metrics surge cares about.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoalScore {
    /// Higher is better. Mean answer-token log-prob, or negative probe PPL.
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
    pub fn load(
        skill_eval: Option<&str>,
        max_eval_tokens: usize,
        max_dev_items: usize,
    ) -> Result<Self> {
        let skill_items = load_skill_items(skill_eval, max_dev_items)?;
        let guard_items = if Path::new("tasks/guard.jsonl").exists() {
            crate::tasks::load_jsonl(Path::new("tasks/guard.jsonl"))?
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
    let guard_ppl = score_text(model, &tokenizer, &spec.guard_text, spec.max_eval_tokens)?.ppl;
    let guard_acc = accuracy(model, model_dir, &spec.guard_items, spec.max_eval_tokens)?;
    if !spec.skill_items.is_empty() {
        let acc = accuracy(model, model_dir, &spec.skill_items, spec.max_eval_tokens)?;
        // Accuracy on a handful of dev items moves in coarse steps, so small edits
        // never register. The goal is the continuous mean log-prob of the correct
        // answer tokens instead (higher is better).
        let goal = -answer_nll(model, &tokenizer, &spec.skill_items, spec.max_eval_tokens)?;
        return Ok(GoalScore {
            goal,
            guard_acc,
            guard_ppl,
            detail: format!(
                "skill_logprob={goal:.6} skill_acc={acc:.4} guard_acc={guard_acc:.4} guard_ppl={guard_ppl:.4}"
            ),
        });
    }
    let probe = if spec.probes.is_empty() {
        score_text(model, &tokenizer, &spec.guard_text, spec.max_eval_tokens)?
    } else {
        score_probes(
            model,
            &tokenizer,
            &spec.probes,
            spec.max_eval_tokens.min(64),
        )?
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

/// Accept only if the goal log-prob improves and the guard set holds.
pub fn accept(before: &GoalScore, after: &GoalScore) -> (bool, String) {
    if after.goal <= before.goal {
        return (
            false,
            format!(
                "goal did not improve ({:.6} -> {:.6})",
                before.goal, after.goal
            ),
        );
    }
    // Guard text perplexity must hold too (within 0.5% relative slack for noise).
    if after.guard_ppl > before.guard_ppl * 1.005 {
        return (
            false,
            format!(
                "guard PPL rose ({:.4} -> {:.4})",
                before.guard_ppl, after.guard_ppl
            ),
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
    (true, "goal log-prob improved and guard held".into())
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
