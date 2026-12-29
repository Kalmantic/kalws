//! Keep the chat history under a token budget for small-context servers.

use serde_json::{json, Value};

/// Rough token estimate: UTF-8 chars / 4 (good enough for budgeting).
pub fn estimate_tokens(messages: &[Value]) -> usize {
    let text = serde_json::to_string(messages).unwrap_or_default();
    text.len().div_ceil(4)
}

/// Truncate/drop old tool outputs until `messages` fit under `budget_tokens`.
/// Keeps system + first user message and the most recent turns.
/// Returns how many trim steps ran (for the run log).
pub fn trim_to_budget(messages: &mut Vec<Value>, budget_tokens: usize) -> u64 {
    if budget_tokens == 0 || messages.len() < 3 {
        return 0;
    }
    let mut steps = 0u64;
    // Cap iterations so a pathological case cannot spin.
    for _ in 0..64 {
        if estimate_tokens(messages) <= budget_tokens {
            break;
        }
        if truncate_oldest_tool(messages) {
            steps += 1;
            continue;
        }
        // Drop the oldest message after the fixed prefix (system + task user).
        if messages.len() <= 4 {
            break;
        }
        messages.remove(2);
        steps += 1;
    }
    steps
}

fn truncate_oldest_tool(messages: &mut [Value]) -> bool {
    // Leave the last two messages alone (current turn).
    let end = messages.len().saturating_sub(2);
    for msg in messages.iter_mut().take(end).skip(2) {
        if msg["role"].as_str() != Some("tool") {
            continue;
        }
        let content = msg["content"].as_str().unwrap_or("");
        if content.len() <= 120 || content.starts_with("[truncated tool output") {
            continue;
        }
        let n = content.len();
        msg["content"] = json!(format!("[truncated tool output was {n} chars]"));
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trims_long_tool_outputs_first() {
        let mut msgs = vec![
            json!({"role":"system","content":"sys"}),
            json!({"role":"user","content":"task"}),
            json!({"role":"assistant","content":"ok","tool_calls":[]}),
            json!({"role":"tool","tool_call_id":"1","content":"x".repeat(4000)}),
            json!({"role":"assistant","content":"next"}),
            json!({"role":"tool","tool_call_id":"2","content":"short"}),
        ];
        let before = estimate_tokens(&msgs);
        let steps = trim_to_budget(&mut msgs, before / 3);
        assert!(steps >= 1);
        let tool = msgs[3]["content"].as_str().unwrap();
        assert!(tool.starts_with("[truncated tool output"));
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[1]["role"], "user");
    }
}
