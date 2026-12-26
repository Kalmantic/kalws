//! Instrumented Qwen3.5 text tower (linear + full attention mix).

mod attention;
mod config;
mod delta_net;
mod delta_rule;
mod edit;
mod forward;
mod layers;
mod linear;
mod mlp;
mod norm;

use std::path::Path;

use candle_core::{Device, Tensor};

use config::{Qwen35RootConfig, TextConfig};
use layers::{load_layer, DecoderLayer, ShardMaps};
use norm::RmsNorm;

use crate::error::{KalwsError, Result};
use crate::hub::safetensors_paths;

pub use config::{Qwen35RootConfig as Qwen35Config, TextConfig as Qwen35TextConfig};

/// Loaded Qwen3.5 language model with f32 weights on the chosen device.
pub struct Qwen35Model {
    cfg: TextConfig,
    device: Device,
    embed: Tensor,
    lm_head: Tensor,
    tied: bool,
    layers: Vec<DecoderLayer>,
    final_norm: RmsNorm,
}

impl Qwen35Model {
    pub fn load(dir: &Path, device: Device) -> Result<Self> {
        let cfg_text = std::fs::read_to_string(dir.join("config.json"))?;
        let root: Qwen35RootConfig = serde_json::from_str(&cfg_text)?;
        let cfg = root.text_config;
        if cfg.hidden_act != "silu" {
            return Err(KalwsError::msg(format!(
                "only silu MLPs supported, got {}",
                cfg.hidden_act
            )));
        }
        let paths = safetensors_paths(dir)?;
        let shards = ShardMaps::open(&paths)?;
        let embed_name = "model.language_model.embed_tokens.weight";
        let embed = shards.load_f32(embed_name, &device)?;
        let tied = cfg.tie_word_embeddings || !shards.has("lm_head.weight");
        let lm_head = if tied {
            embed.clone()
        } else {
            shards.load_f32("lm_head.weight", &device)?
        };
        let (cos, sin) = forward::rope_tables(&cfg, &device)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(load_layer(&shards, &cfg, i, cos.clone(), sin.clone(), &device)?);
        }
        let final_norm = RmsNorm::from_weight(
            shards.load_f32("model.language_model.norm.weight", &device)?,
            cfg.rms_norm_eps,
        );
        Ok(Self {
            cfg,
            device,
            embed,
            lm_head,
            tied,
            layers,
            final_norm,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::Qwen35RootConfig;

  const SAMPLE: &str = r#"{
    "model_type": "qwen3_5",
    "text_config": {
      "vocab_size": 32000,
      "hidden_size": 256,
      "intermediate_size": 512,
      "num_hidden_layers": 2,
      "num_attention_heads": 4,
      "num_key_value_heads": 2,
      "max_position_embeddings": 512,
      "layer_types": ["linear_attention", "full_attention"],
      "linear_num_key_heads": 2,
      "linear_num_value_heads": 4,
      "linear_key_head_dim": 32,
      "linear_value_head_dim": 32,
      "linear_conv_kernel_dim": 4
    }
  }"#;

    #[test]
    fn parses_nested_text_config() {
        let cfg: Qwen35RootConfig = serde_json::from_str(SAMPLE).unwrap();
        assert_eq!(cfg.model_type, "qwen3_5");
        assert_eq!(cfg.text_config.num_hidden_layers, 2);
        assert_eq!(cfg.text_config.layer_kind(0), "linear_attention");
        assert_eq!(cfg.text_config.head_dim(), 64);
        assert_eq!(cfg.text_config.rotary_dim(), 16);
    }
}