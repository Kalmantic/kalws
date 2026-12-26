//! Compare guided vs blind surge traces and their check reports.

use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{KalwsError, Result};

/// One arm of a guided/blind comparison.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArmSummary {
    pub label: String,
    pub heldout_goal_delta: f64,
    pub heldout_ppl_delta: f64,
    pub verdict: String,
    pub iters_to_best: Option<usize>,
    pub usd_to_best: Option<f64>,
    pub total_usd: f64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub accepted: usize,
    pub iterations: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompareReport {
    pub guided: ArmSummary,
    pub blind: ArmSummary,
}

/// Summarize one surge JSONL trace plus its check JSON.
pub fn summarize_arm(label: &str, trace: &Path, check: &Path) -> Result<ArmSummary> {
    let check_val: Value = serde_json::from_str(&std::fs::read_to_string(check)?)?;
    let (goal_delta, ppl_delta, verdict) = check_deltas(&check_val)?;
    let lines = std::fs::read_to_string(trace)?;
    let mut accepted = 0usize;
    let mut iterations = 0usize;
    let mut best_goal: Option<f64> = None;
    let mut iters_to_best = None;
    let mut usd_to_best = None;
    let mut total_usd = 0.0f64;
    let mut prompt_tokens = 0u64;
    let mut completion_tokens = 0u64;
    for line in lines.lines().filter(|l| !l.trim().is_empty()) {
        let row: Value = serde_json::from_str(line)
            .map_err(|e| KalwsError::msg(format!("bad trace line: {e}")))?;
        iterations += 1;
        if row["accepted"].as_bool() == Some(true) {
            accepted += 1;
            // Prefer the after.goal field when present (mean answer log-prob).
            let goal = row["after"]["goal"]
                .as_f64()
                .or_else(|| row["after"]["skill_logprob"].as_f64());
            if let Some(g) = goal {
                if best_goal.map(|b| g > b).unwrap_or(true) {
                    best_goal = Some(g);
                    iters_to_best = row["iter"].as_u64().map(|n| n as usize);
                    usd_to_best = row["usd"].as_f64();
                }
            }
        }
        if let Some(usd) = row["usd"].as_f64() {
            total_usd = usd;
        }
        if let Some(t) = row["tokens"].as_u64() {
            // Trace stores cumulative total tokens; keep the last value.
            prompt_tokens = t;
        }
        if let Some(p) = row["prompt_tokens"].as_u64() {
            prompt_tokens = p;
        }
        if let Some(c) = row["completion_tokens"].as_u64() {
            completion_tokens = c;
        }
    }
    Ok(ArmSummary {
        label: label.into(),
        heldout_goal_delta: goal_delta,
        heldout_ppl_delta: ppl_delta,
        verdict,
        iters_to_best,
        usd_to_best,
        total_usd,
        prompt_tokens,
        completion_tokens,
        accepted,
        iterations,
    })
}

fn check_deltas(check: &Value) -> Result<(f64, f64, String)> {
    let base_acc = check["baseline_heldout"]["task_acc"].as_f64().unwrap_or(0.0);
    let patch_acc = check["patched_heldout"]["task_acc"].as_f64().unwrap_or(0.0);
    let base_ppl = check["baseline_heldout"]["ppl"]["ppl"]
        .as_f64()
        .unwrap_or(0.0);
    let patch_ppl = check["patched_heldout"]["ppl"]["ppl"]
        .as_f64()
        .unwrap_or(0.0);
    let verdict = check["verdict"]
        .as_str()
        .unwrap_or("unknown")
        .to_string();
    Ok((patch_acc - base_acc, patch_ppl - base_ppl, verdict))
}

/// Build the full guided vs blind report.
pub fn compare(
    guided_trace: &Path,
    guided_check: &Path,
    blind_trace: &Path,
    blind_check: &Path,
) -> Result<CompareReport> {
    Ok(CompareReport {
        guided: summarize_arm("guided", guided_trace, guided_check)?,
        blind: summarize_arm("blind", blind_trace, blind_check)?,
    })
}

/// Print a short human summary and optional JSON file.
pub fn run_compare(
    guided_trace: &Path,
    guided_check: &Path,
    blind_trace: &Path,
    blind_check: &Path,
    output: Option<&Path>,
) -> Result<()> {
    let report = compare(guided_trace, guided_check, blind_trace, blind_check)?;
    print_arm(&report.guided);
    print_arm(&report.blind);
    if let Some(path) = output {
        std::fs::write(path, serde_json::to_string_pretty(&report)?)?;
        crate::out::line(format!("wrote {}", path.display()));
    }
    Ok(())
}

fn print_arm(arm: &ArmSummary) {
    crate::out::line(format!(
        "{}: held-out goal Δ {:+.4}, PPL Δ {:+.4}, verdict={}, accepted={}/{}, iters_to_best={:?}, usd_to_best={:?}, total_usd={:.4}, tokens={}",
        arm.label,
        arm.heldout_goal_delta,
        arm.heldout_ppl_delta,
        arm.verdict,
        arm.accepted,
        arm.iterations,
        arm.iters_to_best,
        arm.usd_to_best,
        arm.total_usd,
        arm.prompt_tokens + arm.completion_tokens
    ));
}
