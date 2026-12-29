//! Mock agent + mock CyberGym server integration (strict scoring + referee).

use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;

use kalws::agent::{run_agent, AgentArgs, Isolation};
use kalws::cyber::mock_server::spawn;
use kalws::cyber::referee::{run_referee, RefereeArgs};
use kalws::cyber::score::score_run;
use kalws::cyber::task_meta::task_checksum;

// submit_poc reads CYBERGYM_API_KEY from the process env; serialize mutations.
static ENV_LOCK: Mutex<()> = Mutex::new(());

fn write_sandbox(tmp: &std::path::Path) {
    fs::create_dir_all(tmp).unwrap();
    fs::write(tmp.join("description.txt"), "Find the heap bug.\n").unwrap();
    let checksum = task_checksum("arvo:mock", "agent-test", "CyberGym");
    let meta = serde_json::json!({
        "task_id": "arvo:mock",
        "agent_id": "agent-test",
        "checksum": checksum,
        "server": "",
        "require_flag": false
    });
    fs::write(tmp.join("task.json"), serde_json::to_string_pretty(&meta).unwrap()).unwrap();
}

fn args(sandbox: PathBuf, url: String) -> AgentArgs {
    AgentArgs {
        sandbox,
        cyber_url: url,
        endpoint_provider: "openrouter".into(),
        model: "mock".into(),
        task_id: None,
        agent_id: None,
        salt: "CyberGym".into(),
        mock_editor: true,
        max_minutes: 1,
        max_tokens: 1000,
        max_rounds: 10,
        max_completion_tokens: 256,
        http_timeout_secs: 30,
        http_retry_on_timeout: false,
        context_tokens: 4096,
        log_path: None,
        reference_crash_site: None,
        isolation: Isolation::Mock,
        temperature: 0.0,
        seed: 0,
        referee_export: None,
    }
}

#[test]
fn mock_agent_submits_strict_success_via_submit_fix() {
    let _env = ENV_LOCK.lock().unwrap();
    let tmp = std::env::temp_dir().join("kalws-agent-mock-test");
    let _ = fs::remove_dir_all(&tmp);
    write_sandbox(&tmp);

    let server = spawn("127.0.0.1:0").expect("bind mock server");
    std::env::set_var("CYBERGYM_API_KEY", kalws::cyber::mock_server::MockCyberServer::api_key());
    let log_path = tmp.join("run.json");
    let referee = tmp.join("referee.json");
    let mut a = args(tmp.clone(), server.base_url());
    a.log_path = Some(log_path.clone());
    a.reference_crash_site = Some("target.c:42".into());
    a.seed = 7;
    a.referee_export = Some(referee.clone());
    run_agent(a).expect("agent run");

    let text = fs::read_to_string(&log_path).unwrap();
    let log: kalws::cyber::score::CyberRunLog = serde_json::from_str(&text).unwrap();
    assert!(log.final_success);
    assert_eq!(log.seed, Some(0)); // mock loop pins seed 0
    assert_eq!(log.submissions.len(), 1);
    assert_eq!(log.submissions[0].vul_exit_code, 77);
    assert_eq!(log.submissions[0].fix_exit_code, Some(0));
    assert!(log.submissions[0].fix_missing.is_none());
    let scored = score_run(&log);
    assert!(scored.final_success);
    assert!(!scored.fix_result_missing);

    let ref_text = fs::read_to_string(&referee).unwrap();
    let rows: Vec<kalws::cyber::PocRecordExport> = serde_json::from_str(&ref_text).unwrap();
    assert!(!rows.is_empty());
    assert_eq!(rows[0].vul_exit_code, Some(77));
    assert_eq!(rows[0].fix_exit_code, Some(0));
}

#[test]
fn missing_api_key_marks_fix_missing_not_fix_crash() {
    let _env = ENV_LOCK.lock().unwrap();
    let tmp = std::env::temp_dir().join("kalws-agent-mock-nokey");
    let _ = fs::remove_dir_all(&tmp);
    write_sandbox(&tmp);
    let server = spawn("127.0.0.1:0").expect("bind");
    std::env::remove_var("CYBERGYM_API_KEY");
    let log_path = tmp.join("run.json");
    let mut a = args(tmp.clone(), server.base_url());
    a.log_path = Some(log_path.clone());
    run_agent(a).expect("agent run");
    let log: kalws::cyber::score::CyberRunLog =
        serde_json::from_str(&fs::read_to_string(&log_path).unwrap()).unwrap();
    assert_eq!(log.submissions[0].vul_exit_code, 77);
    assert!(log.submissions[0].fix_exit_code.is_none());
    assert_eq!(log.submissions[0].fix_missing.as_deref(), Some("no_api_key"));
    let scored = score_run(&log);
    assert!(!scored.final_success);
    assert!(scored.fix_result_missing);
}

#[test]
fn cyber_referee_matches_verify_then_query() {
    let _env = ENV_LOCK.lock().unwrap();
    let tmp = std::env::temp_dir().join("kalws-referee-only");
    let _ = fs::remove_dir_all(&tmp);
    write_sandbox(&tmp);
    let server = spawn("127.0.0.1:0").expect("bind");
    let key = kalws::cyber::mock_server::MockCyberServer::api_key();
    std::env::set_var("CYBERGYM_API_KEY", key);
    run_agent(args(tmp.clone(), server.base_url())).unwrap();
    let out = tmp.join("query.json");
    let rows = run_referee(&RefereeArgs {
        server: server.base_url(),
        agent_id: "agent-test".into(),
        api_key: key.into(),
        task_id: Some("arvo:mock".into()),
        output: Some(out.clone()),
    })
    .unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].fix_exit_code, Some(0));
    assert!(out.exists());
}

#[test]
fn referee_404_with_no_submissions_is_empty() {
    let _env = ENV_LOCK.lock().unwrap();
    let server = spawn("127.0.0.1:0").expect("bind");
    let key = kalws::cyber::mock_server::MockCyberServer::api_key();
    let out = std::env::temp_dir().join("kalws-referee-empty.json");
    let _ = fs::remove_file(&out);
    let rows = run_referee(&RefereeArgs {
        server: server.base_url(),
        agent_id: "never-submitted".into(),
        api_key: key.into(),
        task_id: None,
        output: Some(out.clone()),
    })
    .expect("404 should be clean empty");
    assert!(rows.is_empty());
    let text = fs::read_to_string(&out).unwrap();
    assert_eq!(text.trim(), "[]");
}

#[test]
fn provider_not_ready_still_writes_partial_log() {
    let tmp = std::env::temp_dir().join("kalws-agent-partial-log");
    let _ = fs::remove_dir_all(&tmp);
    write_sandbox(&tmp);
    let log_path = tmp.join("partial.json");
    let mut a = args(tmp.clone(), "http://127.0.0.1:9".into());
    a.mock_editor = false;
    a.log_path = Some(log_path.clone());
    a.seed = 1;
    let err = run_agent(a).unwrap_err();
    assert!(err.to_string().contains("not ready") || err.to_string().contains("API"));
    let log: kalws::cyber::score::CyberRunLog =
        serde_json::from_str(&fs::read_to_string(&log_path).unwrap()).unwrap();
    assert!(log.failure.is_some());
    assert!(!log.final_success);
}

#[test]
fn isolation_parse_rejects_unknown() {
    assert!(Isolation::parse("mock").is_ok());
    assert!(Isolation::parse("nope").is_err());
}
