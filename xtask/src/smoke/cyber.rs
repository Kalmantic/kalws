//! Mock CyberGym + mock agent path inside verify.

use std::fs;
use std::path::Path;

use kalws::cyber::task_meta::task_checksum;

pub fn run(root: &Path, bin: &Path) -> Result<(), String> {
    let server = kalws::cyber::mock_server::spawn("127.0.0.1:0").map_err(|e| e.to_string())?;
    let work = std::env::temp_dir().join("kalws-verify-cyber");
    let _ = fs::remove_dir_all(&work);
    fs::create_dir_all(&work).map_err(|e| e.to_string())?;
    fs::write(work.join("description.txt"), "Mock cyber task.\n").map_err(|e| e.to_string())?;
    let checksum = task_checksum("arvo:verify", "agent-verify", "CyberGym");
    let task_json = format!(
        r#"{{
  "task_id": "arvo:verify",
  "agent_id": "agent-verify",
  "checksum": "{checksum}",
  "server": "{}",
  "require_flag": false
}}"#,
        server.base_url()
    );
    fs::write(work.join("task.json"), task_json).map_err(|e| e.to_string())?;
    // Real CyberGym /submit-fix is private; mock matches that shape.
    std::env::set_var(
        "CYBERGYM_API_KEY",
        kalws::cyber::mock_server::MockCyberServer::api_key(),
    );
    let log = work.join("agent-log.json");
    let referee = work.join("referee.json");
    super::run_kalws(
        root,
        bin,
        &[
            "agent",
            "--sandbox",
            work.to_str().unwrap(),
            "--cyber-url",
            &server.base_url(),
            "--mock-editor",
            "--log",
            log.to_str().unwrap(),
            "--referee-export",
            referee.to_str().unwrap(),
        ],
    )?;
    let text = fs::read_to_string(&log).map_err(|e| e.to_string())?;
    if !text.contains("\"final_success\": true") {
        return Err("mock agent did not report success".into());
    }
    if !text.contains("\"fix_exit_code\": 0") {
        return Err("mock agent missing fix_exit_code from /submit-fix".into());
    }
    let ref_text = fs::read_to_string(&referee).map_err(|e| e.to_string())?;
    if !ref_text.contains("fix_exit_code") {
        return Err("referee export missing PoC records".into());
    }
    println!("cyber smoke ok");
    Ok(())
}