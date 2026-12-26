//! Hugging Face Qwen3.5 text-tower config (nested `text_config`).

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen35RootConfig {
    #[serde(default)]
    pub model_type: String,
    pub text_config: TextConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default)]
    pub head_dim: Option<usize>,
    pub max_position_embeddings: usize,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub rope_parameters: RopeParameters,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default = "default_act")]
    pub hidden_act: String,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default = "default_linear_k_heads")]
    pub linear_num_key_heads: usize,
    #[serde(default = "default_linear_v_heads")]
    pub linear_num_value_heads: usize,
    #[serde(default = "default_lin_k_dim")]
    pub linear_key_head_dim: usize,
    #[serde(default = "default_lin_v_dim")]
    pub linear_value_head_dim: usize,
    #[serde(default = "default_conv_kernel")]
    pub linear_conv_kernel_dim: usize,
    #[serde(default = "default_tie")]
    pub tie_word_embeddings: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RopeParameters {
    #[serde(default = "default_rope")]
    pub rope_theta: f64,
    /// Qwen3.5 rotates only this fraction of each attention head (0.25 => 64 of 256).
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f64,
}

impl Default for RopeParameters {
    fn default() -> Self {
        Self {
            rope_theta: default_rope(),
            partial_rotary_factor: default_partial_rotary(),
        }
    }
}

impl TextConfig {
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn rope_theta(&self) -> f64 {
        self.rope_parameters.rope_theta
    }

    /// Rotary width in elements. HF builds inv_freq on this dim, not full head_dim.
    pub fn rotary_dim(&self) -> usize {
        let factor = self.rope_parameters.partial_rotary_factor;
        let dim = ((self.head_dim() as f64) * factor).round() as usize;
        dim.max(2) & !1
    }

    pub fn layer_kind(&self, idx: usize) -> &str {
        self.layer_types
            .get(idx)
            .map(String::as_str)
            .unwrap_or("full_attention")
    }
}

fn default_eps() -> f64 {
    1e-6
}
fn default_rope() -> f64 {
    10_000_000.0
}
fn default_partial_rotary() -> f64 {
    0.25
}
fn default_act() -> String {
    "silu".into()
}
fn default_tie() -> bool {
    true
}
fn default_linear_k_heads() -> usize {
    1
}
fn default_linear_v_heads() -> usize {
    1
}
fn default_lin_k_dim() -> usize {
    64
}
fn default_lin_v_dim() -> usize {
    64
}
fn default_conv_kernel() -> usize {
    4
}