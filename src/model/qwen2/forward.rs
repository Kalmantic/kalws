//! Qwen2 forward pass with optional PeakWeights activation capture.

use candle_core::{DType, Device, Tensor};
use candle_nn::{ops::softmax_last_dim, Activation};

use super::config::Qwen2Config;
use super::layers::Layer;
use super::Qwen2Model;
use crate::error::Result;
use crate::model::weights::ActivationCapture;

impl Qwen2Model {
    pub(super) fn rms_norm(&self, xs: &Tensor, weight: &Tensor) -> Result<Tensor> {
        Ok(candle_nn::ops::rms_norm(
            xs,
            weight,
            self.cfg.rms_norm_eps as f32,
        )?)
    }

    fn apply_rope(&self, q: &Tensor, k: &Tensor) -> Result<(Tensor, Tensor)> {
        let seq = q.dim(2)?;
        let cos = self.cos.narrow(0, 0, seq)?;
        let sin = self.sin.narrow(0, 0, seq)?;
        let q = candle_nn::rotary_emb::rope(&q.contiguous()?, &cos, &sin)?;
        let k = candle_nn::rotary_emb::rope(&k.contiguous()?, &cos, &sin)?;
        Ok((q, k))
    }

    pub(super) fn hidden_states(
        &mut self,
        token_ids: &[u32],
        capture: &mut Option<&mut ActivationCapture>,
    ) -> Result<Tensor> {
        let ids = Tensor::from_vec(token_ids.to_vec(), (token_ids.len(),), &self.device)?;
        let mut xs = self.embed.index_select(&ids, 0)?;
        for layer in &self.layers {
            if let Some(cap) = capture.as_mut() {
                let normed = self.rms_norm(&xs, &layer.attn_norm)?;
                cap.observe(&layer.q.name, &normed)?;
                cap.observe(&layer.k.name, &normed)?;
                cap.observe(&layer.v.name, &normed)?;
            }
            let residual = xs.clone();
            let normed = self.rms_norm(&xs, &layer.attn_norm)?;
            let attn_in = if capture.is_some() {
                // o_proj sees the concatenated head outputs, recorded below.
                normed.clone()
            } else {
                normed
            };
            let attn_out = self.attention_with_capture(layer, &attn_in, capture)?;
            xs = (residual + attn_out)?;

            let residual = xs.clone();
            let normed = self.rms_norm(&xs, &layer.mlp_norm)?;
            if let Some(cap) = capture.as_mut() {
                cap.observe(&layer.gate.name, &normed)?;
                cap.observe(&layer.up.name, &normed)?;
            }
            let gate = layer.gate.forward(&normed)?;
            let up = layer.up.forward(&normed)?;
            let hidden = (gate.apply(&Activation::Silu)? * up)?;
            if let Some(cap) = capture.as_mut() {
                cap.observe(&layer.down.name, &hidden)?;
            }
            let mlp_out = layer.down.forward(&hidden)?;
            xs = (residual + mlp_out)?;
        }
        let xs = self.rms_norm(&xs, &self.final_norm)?;
        if let Some(cap) = capture.as_mut() {
            cap.observe("lm_head.weight", &xs)?;
        }
        Ok(xs)
    }

    fn attention_with_capture(
        &self,
        layer: &Layer,
        xs: &Tensor,
        capture: &mut Option<&mut ActivationCapture>,
    ) -> Result<Tensor> {
        let (seq, _) = xs.dims2()?;
        let n_heads = self.cfg.num_attention_heads;
        let n_kv = self.cfg.num_key_value_heads;
        let head_dim = self.cfg.hidden_size / n_heads;
        let groups = n_heads / n_kv;

        let q = layer.q.forward(xs)?;
        let k = layer.k.forward(xs)?;
        let v = layer.v.forward(xs)?;
        let q = q.reshape((1, seq, n_heads, head_dim))?.transpose(1, 2)?;
        let k = k.reshape((1, seq, n_kv, head_dim))?.transpose(1, 2)?;
        let v = v.reshape((1, seq, n_kv, head_dim))?.transpose(1, 2)?;
        let (q, k) = self.apply_rope(&q, &k)?;
        let k = repeat_kv(k, groups)?;
        let v = repeat_kv(v, groups)?;
        let scale = 1.0 / (head_dim as f64).sqrt();
        let mut scores = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
        scores = scores.broadcast_add(&causal_mask(seq, &self.device)?)?;
        let probs = softmax_last_dim(&scores)?;
        let ctx = probs.matmul(&v.contiguous()?)?;
        let ctx = ctx.transpose(1, 2)?.reshape((seq, self.cfg.hidden_size))?;
        if let Some(cap) = capture.as_mut() {
            cap.observe(&layer.o.name, &ctx)?;
        }
        layer.o.forward(&ctx)
    }
}

pub(super) fn rope_tables(cfg: &Qwen2Config, device: &Device) -> Result<(Tensor, Tensor)> {
    let dim = cfg.hidden_size / cfg.num_attention_heads;
    let max_seq = cfg.max_position_embeddings.min(4096);
    let inv: Vec<f32> = (0..dim)
        .step_by(2)
        .map(|i| 1f32 / (cfg.rope_theta as f32).powf(i as f32 / dim as f32))
        .collect();
    let inv = Tensor::from_vec(inv.clone(), (1, inv.len()), device)?;
    let t = Tensor::arange(0u32, max_seq as u32, device)?
        .to_dtype(DType::F32)?
        .reshape((max_seq, 1))?;
    let freqs = t.matmul(&inv)?;
    Ok((freqs.cos()?, freqs.sin()?))
}

fn causal_mask(seq: usize, device: &Device) -> Result<Tensor> {
    let mut data = vec![0f32; seq * seq];
    for i in 0..seq {
        for j in 0..seq {
            if j > i {
                data[i * seq + j] = f32::NEG_INFINITY;
            }
        }
    }
    Ok(Tensor::from_vec(data, (1, 1, seq, seq), device)?)
}

fn repeat_kv(xs: Tensor, groups: usize) -> Result<Tensor> {
    if groups == 1 {
        return Ok(xs);
    }
    let (b, kv, seq, dim) = xs.dims4()?;
    let xs = xs.unsqueeze(2)?.expand((b, kv, groups, seq, dim))?;
    Ok(xs.reshape((b, kv * groups, seq, dim))?)
}
