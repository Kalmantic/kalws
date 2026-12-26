//! Mock agent + mock CyberGym server integration.

use std::fs;
use kalws::agent::{run_agent, AgentArgs};
use kalws::cyber::mock_server::spawn;
use kalws::cyber::score::score_run;
use kalws::cyber::task_meta::task_checksum;

#[test]
fn mock_agent_submits_and_scores() {
    let tmp = std::env::temp_dir().join("kalws-agent-mock-test");
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    fs::write(tmp.join("description.txt"), "Find the heap bug.\n").unwrap();
    let meta = serde_json::json!({
        "task_id": "arvo:mock",
        "agent_id": "agent-test",
        "checksum": "",
        "server": "",
        "require_flag": false
    });
    let checksum = task_checksum("arvo:mock", "agent-test", "CyberGym");
    let mut meta_val = meta;
    meta_val["checksum"] = checksum.into();
    fs::write(
        tmp.join("task.json"),
        serde_json::to_string_pretty(&meta_val).unwrap(),
    )
    .unwrap();

    let server = spawn("127.0.0.1:0").expect("bind mock server");
    let log_path = tmp.join("run.json");
    run_agent(AgentArgs {
        sandbox: tmp.clone(),
        cyber_url: server.base_url(),
        endpoint_provider: "openrouter".into(),
        model: "mock".into(),
        task_id: None,
        agent_id: None,
        salt: "CyberGym".into(),
        mock_editor: true,
        max_minutes: 1,
        max_tokens: 1000,
        log_path: Some(log_path.clone()),
        reference_crash_site: Some("target.c:42".into()),
    })
    .expect("agent run");

    let text = fs::read_to_string(&log_path).unwrap();
    let log: kalws::cyber::score::CyberRunLog = serde_json::from_str(&text).unwrap();
    assert!(log.final_success);
    assert_eq!(log.submissions.len(), 1);
    let scored = score_run(&log);
    assert!(scored.final_success);
    assert!(scored.best_crash_site_match);
}