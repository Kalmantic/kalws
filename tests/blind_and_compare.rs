//! Blind tool list hides PeakWeights map tools; compare summarizes traces.

use kalws::compare::{compare, summarize_arm};
use kalws::surge::tools::tool_spec;
use serde_json::json;

#[test]
fn blind_tool_spec_hides_map_and_protect() {
    let guided = tool_spec(false);
    let blind = tool_spec(true);
    let guided_names: Vec<&str> = guided
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["function"]["name"].as_str().unwrap())
        .collect();
    let blind_names: Vec<&str> = blind
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["function"]["name"].as_str().unwrap())
        .collect();
    assert!(guided_names.contains(&"read_scan_map"));
    assert!(guided_names.contains(&"list_protected"));
    assert!(!blind_names.contains(&"read_scan_map"));
    assert!(!blind_names.contains(&"list_protected"));
    assert!(blind_names.contains(&"mean_input"));
    assert!(blind_names.contains(&"contrast_direction"));
    assert!(blind_names.contains(&"propose_rank1"));
}

#[test]
fn compare_reports_heldout_deltas_and_budget() {
    let dir = tempfile::tempdir().unwrap();
    let guided_trace = dir.path().join("guided.jsonl");
    let blind_trace = dir.path().join("blind.jsonl");
    let guided_check = dir.path().join("guided-check.json");
    let blind_check = dir.path().join("blind-check.json");
    std::fs::write(
        &guided_trace,
        concat!(
            r#"{"iter":0,"accepted":false,"after":{"goal":-2.0},"usd":0.1,"tokens":100}"#,
            "\n",
            r#"{"iter":1,"accepted":true,"after":{"goal":-1.5},"usd":0.4,"tokens":250}"#,
            "\n",
            r#"{"iter":2,"accepted":true,"after":{"goal":-1.4},"usd":0.7,"tokens":400}"#,
            "\n",
        ),
    )
    .unwrap();
    std::fs::write(
        &blind_trace,
        concat!(
            r#"{"iter":0,"accepted":true,"after":{"goal":-1.8},"usd":0.2,"tokens":120}"#,
            "\n",
        ),
    )
    .unwrap();
    std::fs::write(
        &guided_check,
        json!({
            "baseline_heldout": {"task_acc": 0.1, "ppl": {"ppl": 20.0}},
            "patched_heldout": {"task_acc": 0.2, "ppl": {"ppl": 19.5}},
            "verdict": "accept"
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(
        &blind_check,
        json!({
            "baseline_heldout": {"task_acc": 0.1, "ppl": {"ppl": 20.0}},
            "patched_heldout": {"task_acc": 0.12, "ppl": {"ppl": 20.1}},
            "verdict": "rollback"
        })
        .to_string(),
    )
    .unwrap();

    let report = compare(&guided_trace, &guided_check, &blind_trace, &blind_check).unwrap();
    assert!((report.guided.heldout_goal_delta - 0.1).abs() < 1e-9);
    assert!((report.guided.heldout_ppl_delta - (-0.5)).abs() < 1e-9);
    assert_eq!(report.guided.verdict, "accept");
    assert_eq!(report.guided.iters_to_best, Some(2));
    assert_eq!(report.guided.usd_to_best, Some(0.7));
    assert_eq!(report.guided.accepted, 2);
    assert_eq!(report.blind.verdict, "rollback");
    assert_eq!(report.blind.accepted, 1);

    let arm = summarize_arm("guided", &guided_trace, &guided_check).unwrap();
    assert_eq!(arm.label, "guided");
}
