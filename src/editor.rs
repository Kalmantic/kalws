//! Pluggable editor backends for scan and surge.
//!
//! `--editor-provider openrouter` calls OpenRouter.
//! `--editor-provider kalvin` calls KalGateway, the OpenAI-compatible gateway
//! that serves Kalvin models. Kalvin's hosted MCP is `https://kalvin.kalmantic.com/mcp`.
//! That MCP URL is not a chat endpoint. The Kalvin provider therefore reads the
//! gateway base URL from `KALVIN_BASE_URL` and the caller key from `KALVIN_API_KEY`.

use serde_json::{json, Value};

use crate::error::{KalwsError, Result};

/// Sampling settings sent on every chat call and logged by the agent.
#[derive(Debug, Clone)]
pub struct ChatOpts {
    pub temperature: f64,
    pub seed: Option<u64>,
}

impl Default for ChatOpts {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            seed: Some(0),
        }
    }
}

/// One chat-completions editor.
pub trait EditorProvider {
    fn name(&self) -> &'static str;
    /// True when a live call can be made.
    fn ready(&self) -> bool;
    fn chat(
        &self,
        model: &str,
        messages: &[Value],
        tools: &Value,
        opts: &ChatOpts,
    ) -> Result<Value>;
}

/// OpenRouter editor. Key comes from `OPENROUTER_API_KEY`.
pub struct OpenRouterEditor {
    pub key: Option<String>,
}

impl OpenRouterEditor {
    pub fn from_env() -> Self {
        Self {
            key: env_nonempty("OPENROUTER_API_KEY"),
        }
    }
}

impl EditorProvider for OpenRouterEditor {
    fn name(&self) -> &'static str {
        "openrouter"
    }

    fn ready(&self) -> bool {
        self.key.is_some()
    }

    fn chat(
        &self,
        model: &str,
        messages: &[Value],
        tools: &Value,
        opts: &ChatOpts,
    ) -> Result<Value> {
        let key = self
            .key
            .as_deref()
            .ok_or_else(|| KalwsError::msg("OPENROUTER_API_KEY is not set"))?;
        post_chat(
            "https://openrouter.ai/api/v1/chat/completions",
            key,
            model,
            messages,
            tools,
            opts,
            true,
        )
    }
}

/// Kalvin editor. Models are served by KalGateway.
/// `KALVIN_BASE_URL` is required for a live call. No hosted chat URL is assumed.
pub struct KalvinEditor {
    pub key: Option<String>,
    pub base_url: Option<String>,
}

impl KalvinEditor {
    pub fn from_env() -> Self {
        Self {
            key: env_nonempty("KALVIN_API_KEY"),
            base_url: env_nonempty("KALVIN_BASE_URL"),
        }
    }

    /// OpenAI-compatible chat URL derived from `KALVIN_BASE_URL`.
    pub fn chat_url(&self) -> Result<String> {
        let base = self.base_url.as_deref().ok_or_else(|| {
            KalwsError::msg(
                "KALVIN_BASE_URL is not set. Point it at a KalGateway base URL, for example the documented self-hosted URL http://127.0.0.1:8080/v1",
            )
        })?;
        Ok(chat_completions_url(base))
    }
}

impl EditorProvider for KalvinEditor {
    fn name(&self) -> &'static str {
        "kalvin"
    }

    fn ready(&self) -> bool {
        self.key.is_some() && self.base_url.is_some()
    }

    fn chat(
        &self,
        model: &str,
        messages: &[Value],
        tools: &Value,
        opts: &ChatOpts,
    ) -> Result<Value> {
        let key = self
            .key
            .as_deref()
            .ok_or_else(|| KalwsError::msg("KALVIN_API_KEY is not set"))?;
        let url = self.chat_url()?;
        post_chat(&url, key, model, messages, tools, opts, false)
    }
}

/// Build the provider named by `--editor-provider`.
pub fn provider_from_name(name: &str) -> Result<Box<dyn EditorProvider>> {
    match name {
        "openrouter" => Ok(Box::new(OpenRouterEditor::from_env())),
        "kalvin" => Ok(Box::new(KalvinEditor::from_env())),
        other => Err(KalwsError::msg(format!(
            "unknown editor provider {other}; use openrouter or kalvin"
        ))),
    }
}

/// Join a KalGateway base URL to the confirmed `/v1/chat/completions` path.
pub fn chat_completions_url(base: &str) -> String {
    let base = base.trim().trim_end_matches('/');
    if base.ends_with("/chat/completions") {
        base.to_string()
    } else if base.ends_with("/v1") {
        format!("{base}/chat/completions")
    } else {
        format!("{base}/v1/chat/completions")
    }
}

fn post_chat(
    url: &str,
    key: &str,
    model: &str,
    messages: &[Value],
    tools: &Value,
    opts: &ChatOpts,
    openrouter_headers: bool,
) -> Result<Value> {
    // Always send temperature + seed so runs are reproducible and logged.
    let mut body = json!({
        "model": model,
        "messages": messages,
        "tools": tools,
        "temperature": opts.temperature,
    });
    if let Some(seed) = opts.seed {
        body["seed"] = json!(seed);
    }
    let mut req = ureq::post(url)
        .set("Authorization", &format!("Bearer {key}"))
        .set("Content-Type", "application/json");
    if openrouter_headers {
        req = req
            .set("HTTP-Referer", "https://github.com/Kalmantic/kalws")
            .set("X-Title", "kalws");
    }
    let resp = req
        .send_json(body)
        .map_err(|e| KalwsError::msg(format!("editor HTTP: {e}")))?;
    resp.into_json()
        .map_err(|e| KalwsError::msg(format!("editor JSON: {e}")))
}

fn env_nonempty(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}
