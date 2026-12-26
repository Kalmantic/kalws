//! Surge accept rule uses continuous log-prob and a guard PPL slack.

use kalws::surge::goal::{accept, GoalScore};

fn score(goal: f64, guard_acc: f64, guard_ppl: f64) -> GoalScore {
    GoalScore {
        goal,
        guard_acc,
        guard_ppl,
        detail: String::new(),
    }
}

#[test]
fn accept_when_logprob_rises_and_guard_holds() {
    let before = score(-2.7170, 0.5, 12.0);
    let after = score(-2.6805, 0.5, 12.04);
    let (ok, reason) = accept(&before, &after);
    assert!(ok, "{reason}");
}

#[test]
fn reject_when_goal_does_not_improve() {
    let before = score(-2.7, 0.5, 12.0);
    let after = score(-2.7, 0.5, 12.0);
    let (ok, reason) = accept(&before, &after);
    assert!(!ok);
    assert!(reason.contains("goal did not improve"));
}

#[test]
fn reject_when_guard_ppl_rises_past_half_percent() {
    let before = score(-2.7, 0.5, 10.0);
    let after = score(-2.6, 0.5, 10.06);
    let (ok, reason) = accept(&before, &after);
    assert!(!ok);
    assert!(reason.contains("guard PPL rose"));
}

#[test]
fn reject_when_guard_accuracy_drops() {
    let before = score(-2.7, 1.0, 10.0);
    let after = score(-2.6, 0.5, 10.0);
    let (ok, reason) = accept(&before, &after);
    assert!(!ok);
    assert!(reason.contains("guard accuracy dropped"));
}
