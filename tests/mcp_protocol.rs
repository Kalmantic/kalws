//! MCP initialize and tools/list do not need a model.

use kalws::mcp::handle_request;
use serde_json::json;

#[test]
fn initialize_advertises_tools() {
    let resp = handle_request(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {}
    }));
    assert_eq!(resp["result"]["serverInfo"]["name"], "kalws");
    assert!(resp["result"]["capabilities"]["tools"].is_object());
}

#[test]
fn tools_list_exposes_scan_surge_check() {
    let resp = handle_request(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/list"
    }));
    let names: Vec<&str> = resp["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert!(names.contains(&"scan"));
    assert!(names.contains(&"surge"));
    assert!(names.contains(&"check"));
}
