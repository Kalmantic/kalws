//! Linear layers and one transformer block.

use candle_core::{Device, Tensor};

use super::super::weights::load_f32;
use crate::error::Result;

/// One editable linear layer. Weight is `[out, in]`, same layout as PyTorch.
pub(super) struct Linear {
    pub(super) name: String,
    pub(super) weight: Tensor,
    pub(super) bias: Option<Tensor>,
}

impl Linear {
    pub(super) fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        // xs: [seq, in]  weight: [out, in]  -> [seq, out]
        let w_t = self.weight.t()?;
        let mut out = xs.matmul(&w_t)?;
        if let Some(bias) = &self.bias {
            out = out.broadcast_add(bias)?;
        }
        Ok(out)
    }
}

/// One Qwen2 block: attention plus SwiGLU MLP.
pub(super) struct Layer {
    pub(super) q: Linear,
    pub(super) k: Linear,
    pub(super) v: Linear,
    pub(super) o: Linear,
    pub(super) gate: Linear,
    pub(super) up: Linear,
    pub(super) down: Linear,
    pub(super) attn_norm: Tensor,
    pub(super) mlp_norm: Tensor,
}

pub(super) fn load_layer(
    st: &safetensors::SafeTensors<'_>,
    i: usize,
    device: &Device,
) -> Result<Layer> {
    let p = format!("model.layers.{i}");
    Ok(Layer {
        q: load_linear(st, &format!("{p}.self_attn.q_proj"), true, device)?,
        k: load_linear(st, &format!("{p}.self_attn.k_proj"), true, device)?,
        v: load_linear(st, &format!("{p}.self_attn.v_proj"), true, device)?,
        o: load_linear(st, &format!("{p}.self_attn.o_proj"), false, device)?,
        gate: load_linear(st, &format!("{p}.mlp.gate_proj"), false, device)?,
        up: load_linear(st, &format!("{p}.mlp.up_proj"), false, device)?,
        down: load_linear(st, &format!("{p}.mlp.down_proj"), false, device)?,
        attn_norm: load_f32(st, &format!("{p}.input_layernorm.weight"), device)?,
        mlp_norm: load_f32(st, &format!("{p}.post_attention_layernorm.weight"), device)?,
    })
}

fn load_linear(
    st: &safetensors::SafeTensors<'_>,
    prefix: &str,
    bias: bool,
    device: &Device,
) -> Result<Linear> {
    let name = format!("{prefix}.weight");
    let weight = load_f32(st, &name, device)?;
    let bias = if bias {
        Some(load_f32(st, &format!("{prefix}.bias"), device)?)
    } else {
        None
    };
    Ok(Linear { name, weight, bias })
}
