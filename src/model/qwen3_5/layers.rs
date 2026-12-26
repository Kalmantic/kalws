//! Decoder layers and safetensors loading (multi-shard).

use std::path::PathBuf;

use memmap2::Mmap;
use safetensors::SafeTensors;

use super::attention::FullAttention;
use super::config::TextConfig;
use super::delta_net::GatedDeltaNet;
use super::linear::Linear;

pub(super) fn layer_linears(layer: &DecoderLayer) -> Vec<&Linear> {
    let mut v = vec![&layer.mlp.gate, &layer.mlp.up, &layer.mlp.down];
    match &layer.mixer {
        TokenMixer::Full(a) => {
            v.extend([&a.q, &a.k, &a.v, &a.o]);
        }
        TokenMixer::Linear(d) => {
            v.extend([
                &d.in_proj_qkv,
                &d.in_proj_z,
                &d.in_proj_b,
                &d.in_proj_a,
                &d.out_proj,
            ]);
        }
    }
    v
}
use super::mlp::Mlp;
use super::norm::RmsNorm;
use crate::error::{KalwsError, Result};
use crate::model::weights::{has_tensor, load_f32};

pub(super) enum TokenMixer {
    Full(FullAttention),
    Linear(GatedDeltaNet),
}

pub(super) struct DecoderLayer {
    pub mixer: TokenMixer,
    pub mlp: Mlp,
    pub input_norm: RmsNorm,
    pub post_norm: RmsNorm,
}

pub(super) struct ShardMaps {
    pub shards: Vec<Mmap>,
}

impl ShardMaps {
    pub fn open(paths: &[PathBuf]) -> Result<Self> {
        let mut shards = Vec::with_capacity(paths.len());
        for path in paths {
            let file = std::fs::File::open(path)?;
            shards.push(unsafe { Mmap::map(&file)? });
        }
        Ok(Self { shards })
    }

    pub fn load_f32(
        &self,
        name: &str,
        device: &candle_core::Device,
    ) -> Result<candle_core::Tensor> {
        for mmap in &self.shards {
            let st = SafeTensors::deserialize(mmap)
                .map_err(|e| KalwsError::msg(format!("safetensors: {e}")))?;
            if has_tensor(&st, name) {
                return load_f32(&st, name, device);
            }
        }
        Err(KalwsError::msg(format!("missing tensor {name}")))
    }

    pub fn has(&self, name: &str) -> bool {
        for mmap in &self.shards {
            if let Ok(st) = SafeTensors::deserialize(mmap) {
                if has_tensor(&st, name) {
                    return true;
                }
            }
        }
        false
    }
}

pub(super) fn load_layer(
    st: &ShardMaps,
    cfg: &TextConfig,
    idx: usize,
    cos: candle_core::Tensor,
    sin: candle_core::Tensor,
    device: &candle_core::Device,
) -> Result<DecoderLayer> {
    let prefix = format!("model.language_model.layers.{idx}");
    let kind = cfg.layer_kind(idx);
    let mixer = if kind == "linear_attention" {
        let lp = format!("{prefix}.linear_attn");
        let (num_v, num_k, hk, hv, key_dim, value_dim, conv_dim, _) = GatedDeltaNet::dims(cfg);
        let _ = (num_v, num_k, hk, hv, key_dim, value_dim, conv_dim);
        let net = GatedDeltaNet::assemble(
            cfg,
            load_lin(st, &format!("{lp}.in_proj_qkv"), false, device)?,
            load_lin(st, &format!("{lp}.in_proj_z"), false, device)?,
            load_lin(st, &format!("{lp}.in_proj_b"), false, device)?,
            load_lin(st, &format!("{lp}.in_proj_a"), false, device)?,
            load_lin(st, &format!("{lp}.out_proj"), false, device)?,
            st.load_f32(&format!("{lp}.conv1d.weight"), device)?,
            st.load_f32(&format!("{lp}.dt_bias"), device)?,
            st.load_f32(&format!("{lp}.A_log"), device)?,
            st.load_f32(&format!("{lp}.norm.weight"), device)?,
        )?;
        TokenMixer::Linear(net)
    } else {
        let ap = format!("{prefix}.self_attn");
        let head_dim = cfg.head_dim();
        let n_heads = cfg.num_attention_heads;
        let n_kv = cfg.num_key_value_heads;
        let groups = n_heads / n_kv;
        let bias = cfg.attention_bias;
        let q = load_lin(
            st,
            &format!("{ap}.q_proj"),
            bias,
            device,
        )?;
        let attn = FullAttention::wrap(
            q,
            load_lin(st, &format!("{ap}.k_proj"), bias, device)?,
            load_lin(st, &format!("{ap}.v_proj"), bias, device)?,
            load_lin(st, &format!("{ap}.o_proj"), bias, device)?,
            st.load_f32(&format!("{ap}.q_norm.weight"), device)?,
            st.load_f32(&format!("{ap}.k_norm.weight"), device)?,
            cfg.rms_norm_eps,
            head_dim,
            n_heads,
            n_kv,
            groups,
            cos,
            sin,
        );
        TokenMixer::Full(attn)
    };
    let mp = format!("{prefix}.mlp");
    let mlp = Mlp {
        gate: load_lin(st, &format!("{mp}.gate_proj"), false, device)?,
        up: load_lin(st, &format!("{mp}.up_proj"), false, device)?,
        down: load_lin(st, &format!("{mp}.down_proj"), false, device)?,
    };
    Ok(DecoderLayer {
        mixer,
        mlp,
        input_norm: RmsNorm::from_weight(
            st.load_f32(&format!("{prefix}.input_layernorm.weight"), device)?,
            cfg.rms_norm_eps,
        ),
        post_norm: RmsNorm::from_weight(
            st.load_f32(&format!("{prefix}.post_attention_layernorm.weight"), device)?,
            cfg.rms_norm_eps,
        ),
    })
}

fn load_lin(st: &ShardMaps, prefix: &str, bias: bool, device: &candle_core::Device) -> Result<Linear> {
    let name = format!("{prefix}.weight");
    let weight = st.load_f32(&name, device)?;
    let bias_t = if bias && st.has(&format!("{prefix}.bias")) {
        Some(st.load_f32(&format!("{prefix}.bias"), device)?)
    } else {
        None
    };
    Ok(Linear {
        name,
        weight,
        bias: bias_t,
    })
}