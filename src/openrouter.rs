//! Token and dollar usage accumulated across editor calls.

use serde_json::Value;

/// Token and dollar usage accumulated across editor calls.
#[derive(Debug, Clone, Default)]
pub struct Usage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub usd: f64,
}

impl Usage {
    pub fn total_tokens(&self) -> u64 {
        self.prompt_tokens + self.completion_tokens
    }

    pub fn add_response(&mut self, resp: &Value) {
        let usage = &resp["usage"];
        self.prompt_tokens += usage["prompt_tokens"].as_u64().unwrap_or(0);
        self.completion_tokens += usage["completion_tokens"].as_u64().unwrap_or(0);
        // OpenRouter may report cost directly. Otherwise keep the token counts only.
        if let Some(cost) = usage["cost"].as_f64() {
            self.usd += cost;
        } else if let Some(cost) = resp["usage"]["total_cost"].as_f64() {
            self.usd += cost;
        }
    }
}
