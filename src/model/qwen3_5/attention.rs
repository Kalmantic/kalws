//! Full self-attention layers (gated query, Q/K RMS norms).

use candle_core::{D, Device, Tensor};
use candle_nn::ops::softmax_last_dim;

use super::linear::Linear;
use super::norm::RmsNorm;
use crate::error::Result;

pub(super) struct FullAttention {
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub o: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    n_heads: usize,
    n_kv: usize,
    groups: usize,
    head_dim: usize,
    pub cos: Tensor,
    pub sin: Tensor,
}

impl FullAttention {
    #[allow(clippy::too_many_arguments)]
    pub fn wrap(
        q: Linear,
        k: Linear,
        v: Linear,
        o: Linear,
        q_w: Tensor,
        k_w: Tensor,
        eps: f64,
        head_dim: usize,
        n_heads: usize,
        n_kv: usize,
        groups: usize,
        cos: Tensor,
        sin: Tensor,
    ) -> Self {
        Self {
            q,
            k,
            v,
            o,
            q_norm: RmsNorm::from_weight(q_w, eps),
            k_norm: RmsNorm::from_weight(k_w, eps),
            n_heads,
            n_kv,
            groups,
            head_dim,
            cos,
            sin,
        }
    }

    pub fn forward(
        &self,
        xs: &Tensor,
        mask: Option<&Tensor>,
        capture_o_input: Option<&str>,
        cap: &mut Option<&mut crate::model::weights::ActivationCapture>,
    ) -> Result<Tensor> {
        let (seq, _) = xs.dims2()?;
        let q_out = self.q.forward(xs)?;
        let q_out = q_out.reshape((seq, self.n_heads, self.head_dim * 2))?;
        let query = q_out.narrow(D::Minus1, 0, self.head_dim)?;
        let gate = q_out.narrow(D::Minus1, self.head_dim, self.head_dim)?;

        let mut q = self.q_norm.forward(&query)?.unsqueeze(0)?.transpose(1, 2)?;
        let k_raw = self.k.forward(xs)?;
        let k_raw = k_raw.reshape((seq, self.n_kv, self.head_dim))?;
        let mut k = self.k_norm.forward(&k_raw)?.unsqueeze(0)?.transpose(1, 2)?;
        let v = self
            .v
            .forward(xs)?
            .reshape((seq, self.n_kv, self.head_dim))?
            .unsqueeze(0)?
            .transpose(1, 2)?;

        let cos = self.cos.narrow(0, 0, seq)?;
        let sin = self.sin.narrow(0, 0, seq)?;
        // Partial RoPE: rotate the first rotary_dim channels and pass the rest through.
        q = apply_partial_rope(&q, &cos, &sin)?;
        k = apply_partial_rope(&k, &cos, &sin)?;

        let k = repeat_kv(k, self.groups)?;
        let v = repeat_kv(v, self.groups)?;
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let mut scores = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
        if let Some(m) = mask {
            scores = scores.broadcast_add(m)?;
        }
        let probs = softmax_last_dim(&scores)?;
        let ctx = probs.matmul(&v.contiguous()?)?;
        let ctx = ctx.transpose(1, 2)?.reshape((seq, self.n_heads, self.head_dim))?;
        let gate = candle_nn::ops::sigmoid(&gate.to_dtype(candle_core::DType::F32)?)?
            .to_dtype(ctx.dtype())?;
        let ctx = ctx.broadcast_mul(&gate)?;
        let ctx = ctx.reshape((seq, self.n_heads * self.head_dim))?;
        if let (Some(name), Some(c)) = (capture_o_input, cap.as_mut()) {
            c.observe(name, &ctx)?;
        }
        self.o.forward(&ctx)
    }
}

pub(super) fn causal_mask(seq: usize, device: &Device) -> Result<Tensor> {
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

fn apply_partial_rope(xs: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let rotary_dim = cos.dim(1)? * 2;
    let head_dim = xs.dim(3)?;
    if rotary_dim >= head_dim {
        return Ok(candle_nn::rotary_emb::rope(&xs.contiguous()?, cos, sin)?);
    }
    let rot = xs.narrow(3, 0, rotary_dim)?.contiguous()?;
    let pass = xs.narrow(3, rotary_dim, head_dim - rotary_dim)?;
    let rotated = candle_nn::rotary_emb::rope(&rot, cos, sin)?;
    Ok(Tensor::cat(&[&rotated, &pass], 3)?)
}

fn repeat_kv(xs: Tensor, groups: usize) -> Result<Tensor> {
    if groups == 1 {
        return Ok(xs);
    }
    let (b, kv, s, dim) = xs.dims4()?;
    let xs = xs.unsqueeze(2)?.expand((b, kv, groups, s, dim))?;
    Ok(xs.reshape((b, kv * groups, s, dim))?)
}