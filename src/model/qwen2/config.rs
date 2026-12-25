//! Hugging Face Qwen2 config fields that kalws needs.

use serde::Deserialize;

/// Subset of Hugging Face Qwen2 config.json that we need.
#[derive(Debug, Clone, Deserialize)]
pub struct Qwen2Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    // Kept so Hub config.json still deserializes. Phase 1 does not read it.
    #[allow(dead_code)]
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rope")]
    pub rope_theta: f64,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_tie")]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_act")]
    pub hidden_act: String,
}

fn default_rope() -> f64 {
    10_000.0
}
fn default_eps() -> f64 {
    1e-6
}
fn default_tie() -> bool {
    true
}
fn default_act() -> String {
    "silu".into()
}
