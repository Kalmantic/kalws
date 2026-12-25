//! Check verdict uses held-out thresholds.

use kalws::check::Thresholds;

struct Case {
    held_base_acc: f64,
    held_patch_acc: f64,
    held_rand_acc: f64,
    ppl_base: f64,
    ppl_patch: f64,
    ppl_rand: f64,
    guard_base: f64,
    guard_patch: f64,
    n_items: usize,
}

fn decide(c: &Case, t: &Thresholds) -> &'static str {
    let goal_delta = c.held_patch_acc - c.held_base_acc;
    let ppl_delta = c.ppl_patch - c.ppl_base;
    let guard_drop = c.guard_base - c.guard_patch;
    let used_tasks = c.n_items > 0;
    let goal_ok = if used_tasks {
        goal_delta + 1e-12 >= t.min_goal_delta
    } else {
        ppl_delta <= t.max_ppl_increase
    };
    if !goal_ok || ppl_delta > t.max_ppl_increase || guard_drop > t.max_guard_drop + 1e-12 {
        return "rollback";
    }
    if used_tasks && c.held_patch_acc + 1e-12 < c.held_rand_acc {
        return "rollback";
    }
    if !used_tasks && c.ppl_patch > c.ppl_rand {
        return "rollback";
    }
    "accept"
}

fn thresholds() -> Thresholds {
    Thresholds {
        min_goal_delta: 0.0,
        max_guard_drop: 0.0,
        max_ppl_increase: 0.05,
    }
}

#[test]
fn rollback_when_guard_drops() {
    let case = Case {
        held_base_acc: 0.5,
        held_patch_acc: 0.75,
        held_rand_acc: 0.5,
        ppl_base: 10.0,
        ppl_patch: 10.0,
        ppl_rand: 10.1,
        guard_base: 1.0,
        guard_patch: 0.5,
        n_items: 4,
    };
    assert_eq!(decide(&case, &thresholds()), "rollback");
}

#[test]
fn accept_when_heldout_improves_and_guard_holds() {
    let case = Case {
        held_base_acc: 0.5,
        held_patch_acc: 0.75,
        held_rand_acc: 0.5,
        ppl_base: 10.0,
        ppl_patch: 10.01,
        ppl_rand: 10.2,
        guard_base: 1.0,
        guard_patch: 1.0,
        n_items: 4,
    };
    assert_eq!(decide(&case, &thresholds()), "accept");
}
