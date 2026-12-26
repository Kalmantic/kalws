//! JSON report and human-readable check summary.

use serde::Serialize;

use super::items::FlipCounts;
use crate::eval::EvalScore;
use crate::stats::{bootstrap_mean_ci, wilson_interval};

/// Thresholds that decide accept versus rollback.
#[derive(Debug, Clone, Serialize)]
pub struct Thresholds {
    pub min_goal_delta: f64,
    pub max_guard_drop: f64,
    pub max_ppl_increase: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct SplitScore {
    pub ppl: EvalScore,
    pub ppl_ci: (f64, f64, f64),
    pub task_acc: f64,
    pub task_ci: (f64, f64),
    pub n_items: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct CheckReport {
    pub baseline_dev: SplitScore,
    pub baseline_heldout: SplitScore,
    pub patched_dev: SplitScore,
    pub patched_heldout: SplitScore,
    pub random_heldout: SplitScore,
    pub guard_baseline: f64,
    pub guard_patched: f64,
    pub guard_ci: (f64, f64),
    pub item_flips: FlipCounts,
    pub token_rescues: usize,
    pub token_regressions: usize,
    pub verdict: String,
    pub reason: String,
    pub thresholds: Thresholds,
}

/// Accept only on held-out improvement that clears the configured thresholds.
pub fn verdict(report: &CheckReport) -> (String, String) {
    let goal_delta = report.patched_heldout.task_acc - report.baseline_heldout.task_acc;
    let ppl_delta = report.patched_heldout.ppl.ppl - report.baseline_heldout.ppl.ppl;
    let guard_drop = report.guard_baseline - report.guard_patched;
    let used_tasks = report.patched_heldout.n_items > 0;
    let goal_ok = if used_tasks {
        goal_delta + 1e-12 >= report.thresholds.min_goal_delta
    } else {
        // No held-out tasks: require PPL not to rise past the threshold.
        ppl_delta <= report.thresholds.max_ppl_increase
    };
    if !goal_ok {
        return (
            "rollback".into(),
            format!("held-out goal delta {goal_delta:.4} missed the threshold"),
        );
    }
    if ppl_delta > report.thresholds.max_ppl_increase {
        return (
            "rollback".into(),
            format!("held-out PPL rose by {ppl_delta:.4}"),
        );
    }
    if guard_drop > report.thresholds.max_guard_drop + 1e-12 {
        return (
            "rollback".into(),
            format!("guard accuracy dropped by {guard_drop:.4}"),
        );
    }
    if used_tasks && report.patched_heldout.task_acc + 1e-12 < report.random_heldout.task_acc {
        return (
            "rollback".into(),
            "patched held-out accuracy lost to the matched random control".into(),
        );
    }
    if !used_tasks && report.patched_heldout.ppl.ppl > report.random_heldout.ppl.ppl {
        return (
            "rollback".into(),
            "patched held-out PPL lost to the matched random control".into(),
        );
    }
    ("accept".into(), "held-out thresholds cleared".into())
}

pub fn split_score(ppl: EvalScore, nlls: &[f64], correct: usize, n_items: usize) -> SplitScore {
    let (mean, lo, hi) = bootstrap_mean_ci(nlls, 400, 7);
    let _ = mean;
    let task_acc = if n_items == 0 {
        0.0
    } else {
        correct as f64 / n_items as f64
    };
    SplitScore {
        ppl,
        ppl_ci: (nlls_to_ppl(lo), nlls_to_ppl(hi), nlls_to_ppl(mean)),
        task_acc,
        task_ci: wilson_interval(correct, n_items, 1.96),
        n_items,
    }
}

fn nlls_to_ppl(nll: f64) -> f64 {
    nll.exp()
}

pub fn print_summary(report: &CheckReport) {
    crate::out::line("kalws check");
    crate::out::line(format!(
        "held-out PPL  baseline={:.4}  patched={:.4}  random={:.4}",
        report.baseline_heldout.ppl.ppl,
        report.patched_heldout.ppl.ppl,
        report.random_heldout.ppl.ppl
    ));
    crate::out::line(format!(
        "held-out PPL CI patched [{:.4}, {:.4}]",
        report.patched_heldout.ppl_ci.0, report.patched_heldout.ppl_ci.1
    ));
    crate::out::line(format!(
        "held-out task acc  baseline={:.3}  patched={:.3}  random={:.3}  n={}",
        report.baseline_heldout.task_acc,
        report.patched_heldout.task_acc,
        report.random_heldout.task_acc,
        report.patched_heldout.n_items
    ));
    crate::out::line(format!(
        "dev PPL  baseline={:.4}  patched={:.4}",
        report.baseline_dev.ppl.ppl, report.patched_dev.ppl.ppl
    ));
    crate::out::line(format!(
        "guard acc  baseline={:.3}  patched={:.3}",
        report.guard_baseline, report.guard_patched
    ));
    crate::out::line(format!(
        "items rescues={} regressions={}  tokens rescues={} regressions={}",
        report.item_flips.rescues,
        report.item_flips.regressions,
        report.token_rescues,
        report.token_regressions
    ));
    crate::out::line(format!("verdict={}  {}", report.verdict, report.reason));
}

/// Verdict used when a patch stores no changed indices.
pub fn noop_verdict() -> (String, String) {
    ("noop".into(), "patch made no weight change".into())
}
