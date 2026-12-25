//! Instrumented Qwen2 / Qwen2.5 causal LM.
//!
//! Candle's stock `qwen2` module does not expose per-layer activations or
//! mutable weights, so this module reimplements the same math with capture
//! hooks. Config is parsed with serde so we stay compatible with Hub JSON.

mod config;
mod edit;
mod forward;
mod layers;

use std::fs::File;
use std::path::Path;

use candle_core::{Device, Tensor};
use memmap2::Mmap;

use super::weights::{has_tensor, load_f32};
use crate::error::{KalwsError, Result};
use crate::hub::safetensors_paths;
use config::Qwen2Config;
use layers::{load_layer, Layer};

/// Loaded Qwen2 model with f32 weights on the chosen device.
pub struct Qwen2Model {
    cfg: Qwen2Config,
    device: Device,
    embed: Tensor,
    lm_head: Tensor,
    tied: bool,
    layers: Vec<Layer>,
    final_norm: Tensor,
    cos: Tensor,
    sin: Tensor,
}

impl Qwen2Model {
    /// Load config. Tokenizer is separate. Weights are memory-mapped then copied to f32.
    pub fn load(dir: &Path, device: Device) -> Result<Self> {
        let cfg_text = std::fs::read_to_string(dir.join("config.json"))?;
        // Parse with Candle's Qwen2 config so we stay aligned with candle-transformers.
        let _candle_cfg: candle_transformers::models::qwen2::Config =
            serde_json::from_str(&cfg_text)?;
        let cfg: Qwen2Config = serde_json::from_str(&cfg_text)?;
        if cfg.hidden_act != "silu" {
            return Err(KalwsError::msg(format!(
                "only silu MLPs are supported, got {}",
                cfg.hidden_act
            )));
        }
        let paths = safetensors_paths(dir)?;
        if paths.len() != 1 {
            return Err(KalwsError::msg(
                "phase 1 loads a single model.safetensors file",
            ));
        }
        let file = File::open(&paths[0])?;
        // Memory-map the checkpoint so we do not copy the file twice.
        let mmap = unsafe { Mmap::map(&file)? };
        let st = safetensors::SafeTensors::deserialize(&mmap)
            .map_err(|e| KalwsError::msg(format!("safetensors: {e}")))?;

        let embed = load_f32(&st, "model.embed_tokens.weight", &device)?;
        let tied = cfg.tie_word_embeddings || !has_tensor(&st, "lm_head.weight");
        let lm_head = if tied {
            embed.clone()
        } else {
            load_f32(&st, "lm_head.weight", &device)?
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(load_layer(&st, i, &device)?);
        }
        let final_norm = load_f32(&st, "model.norm.weight", &device)?;
        let (cos, sin) = forward::rope_tables(&cfg, &device)?;
        Ok(Self {
            cfg,
            device,
            embed,
            lm_head,
            tied,
            layers,
            final_norm,
            cos,
            sin,
        })
    }
}
