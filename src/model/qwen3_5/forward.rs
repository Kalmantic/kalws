//! Forward pass with PeakWeights activation capture.

use candle_core::{DType, Device, Tensor};

use super::attention::causal_mask;
use super::config::TextConfig;
use super::layers::{DecoderLayer, TokenMixer};
use super::Qwen35Model;
use crate::error::Result;
use crate::model::weights::ActivationCapture;

impl Qwen35Model {
    pub(super) fn hidden_states(
        &mut self,
        token_ids: &[u32],
        capture: &mut Option<&mut ActivationCapture>,
    ) -> Result<Tensor> {
        let ids = Tensor::from_vec(token_ids.to_vec(), (token_ids.len(),), &self.device)?;
        let mut xs = self.embed.index_select(&ids, 0)?;
        let seq = token_ids.len();
        let mask = if seq > 1 {
            Some(causal_mask(seq, &self.device)?)
        } else {
            None
        };
        for layer in &mut self.layers {
            let residual = xs.clone();
            let normed = layer.input_norm.forward(&xs)?;
            capture_linear_inputs(capture, layer, &normed)?;
            let mixed = match &mut layer.mixer {
                TokenMixer::Full(attn) => {
                    let o_name = attn.o.name.clone();
                    attn.forward(&normed, mask.as_ref(), Some(&o_name), capture)?
                }
                TokenMixer::Linear(dn) => dn.forward(&normed, capture)?,
            };
            xs = (residual + mixed)?;

            let residual = xs.clone();
            let normed = layer.post_norm.forward(&xs)?;
            if let Some(cap) = capture.as_mut() {
                cap.observe(&layer.mlp.gate.name, &normed)?;
                cap.observe(&layer.mlp.up.name, &normed)?;
            }
            let gate = layer.mlp.gate.forward(&normed)?;
            let up = layer.mlp.up.forward(&normed)?;
            let hidden = (gate.apply(&candle_nn::Activation::Silu)? * up)?;
            if let Some(cap) = capture.as_mut() {
                cap.observe(&layer.mlp.down.name, &hidden)?;
            }
            let mlp_out = layer.mlp.down.forward(&hidden)?;
            xs = (residual + mlp_out)?;
        }
        let xs = self.final_norm.forward(&xs)?;
        if let Some(cap) = capture.as_mut() {
            cap.observe("lm_head.weight", &xs)?;
        }
        Ok(xs)
    }
}

fn capture_linear_inputs(
    capture: &mut Option<&mut ActivationCapture>,
    layer: &DecoderLayer,
    normed: &Tensor,
) -> Result<()> {
    let Some(cap) = capture.as_mut() else {
        return Ok(());
    };
    match &layer.mixer {
        TokenMixer::Full(attn) => {
            cap.observe(&attn.q.name, normed)?;
            cap.observe(&attn.k.name, normed)?;
            cap.observe(&attn.v.name, normed)?;
        }
        TokenMixer::Linear(dn) => {
            cap.observe(&dn.in_proj_qkv.name, normed)?;
            cap.observe(&dn.in_proj_z.name, normed)?;
            cap.observe(&dn.in_proj_b.name, normed)?;
            cap.observe(&dn.in_proj_a.name, normed)?;
        }
    }
    Ok(())
}

pub(super) fn rope_tables(cfg: &TextConfig, device: &Device) -> Result<(Tensor, Tensor)> {
    // HF: dim = int(head_dim * partial_rotary_factor); inv_freq uses that dim.
    let dim = cfg.rotary_dim();
    let max_seq = cfg.max_position_embeddings.min(4096);
    let inv: Vec<f32> = (0..dim)
        .step_by(2)
        .map(|i| 1f32 / (cfg.rope_theta() as f32).powf(i as f32 / dim as f32))
        .collect();
    let inv = Tensor::from_vec(inv.clone(), (1, inv.len()), device)?;
    let t = Tensor::arange(0u32, max_seq as u32, device)?
        .to_dtype(DType::F32)?
        .reshape((max_seq, 1))?;
    let freqs = t.matmul(&inv)?;
    Ok((freqs.cos()?, freqs.sin()?))
}