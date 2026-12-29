//! Stats helpers and bundled JSONL tasks.

use kalws::stats::{bootstrap_mean_ci, wilson_interval};
use kalws::tasks::{load_jsonl, load_task_dir};

#[test]
fn wilson_interval_covers_half() {
    let (lo, hi) = wilson_interval(5, 10, 1.96);
    assert!(lo < 0.5 && hi > 0.5);
}

#[test]
fn bootstrap_mean_is_stable_on_constant_values() {
    let (mean, lo, hi) = bootstrap_mean_ci(&[2.0, 2.0, 2.0, 2.0], 200, 3);
    assert!((mean - 2.0).abs() < 1e-12);
    assert!((lo - 2.0).abs() < 1e-12);
    assert!((hi - 2.0).abs() < 1e-12);
}

#[test]
fn bundled_tasks_have_dev_and_heldout_splits() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let math = load_jsonl(&root.join("tasks/math.jsonl")).unwrap();
    let security = load_jsonl(&root.join("tasks/security.jsonl")).unwrap();
    let guard = load_jsonl(&root.join("tasks/guard.jsonl")).unwrap();
    assert_eq!(math.iter().filter(|i| i.split == "dev").count(), 100);
    assert_eq!(math.iter().filter(|i| i.split == "heldout").count(), 200);
    assert!(math.iter().all(|i| i.kind == "exact"));
    assert!(math.iter().all(|i| i.prompt.len() <= 180));
    assert!(security.iter().all(|i| i.kind == "mcq"));
    assert!(!guard.is_empty());
    let all = load_task_dir(&root.join("tasks")).unwrap();
    assert!(all.len() >= math.len() + security.len() + guard.len());
}

#[test]
fn pride_eval_is_thousands_of_words() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(root.join("eval/smoke/neutral/pride_full.txt")).unwrap();
    let words = text.split_whitespace().count();
    assert!(words >= 3000, "expected a few thousand words, got {words}");
}
