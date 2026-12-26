//! Gated DeltaNet linear-attention block (text tower).

use candle_core::{D, DType, Tensor};

use super::config::TextConfig;
use super::linear::Linear;
use super::norm::{l2_norm, repeat_interleave, rms_norm_gated};
use crate::error::Result;

pub(super) struct GatedDeltaNet {
    pub in_proj_qkv: Linear,
    pub in_proj_z: Linear,
    pub in_proj_b: Linear,
    pub in_proj_a: Linear,
    pub out_proj: Linear,
    conv_weight: Tensor,
    dt_bias: Tensor,
    neg_a: Tensor,
    norm_weight: Tensor,
    norm_eps: f64,
    num_v_heads: usize,
    num_k_heads: usize,
    head_k_dim: usize,
    head_v_dim: usize,
    key_dim: usize,
    value_dim: usize,
    conv_kernel: usize,
    conv_dim: usize,
}

impl GatedDeltaNet {
    pub fn dims(
        cfg: &TextConfig,
    ) -> (usize, usize, usize, usize, usize, usize, usize, usize) {
        let num_v = cfg.linear_num_value_heads;
        let num_k = cfg.linear_num_key_heads;
        let hk = cfg.linear_key_head_dim;
        let hv = cfg.linear_value_head_dim;
        let key_dim = hk * num_k;
        let value_dim = hv * num_v;
        let conv_dim = key_dim * 2 + value_dim;
        (
            num_v,
            num_k,
            hk,
            hv,
            key_dim,
            value_dim,
            conv_dim,
            cfg.linear_conv_kernel_dim,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn assemble(
        cfg: &TextConfig,
        in_proj_qkv: Linear,
        in_proj_z: Linear,
        in_proj_b: Linear,
        in_proj_a: Linear,
        out_proj: Linear,
        conv_weight: Tensor,
        dt_bias: Tensor,
        a_log: Tensor,
        norm_weight: Tensor,
    ) -> Result<Self> {
        let (num_v, num_k, hk, hv, key_dim, value_dim, conv_dim, conv_kernel) = Self::dims(cfg);
        let dt_bias_f = dt_bias.to_dtype(DType::F32)?;
        let neg_a = (&a_log.to_dtype(DType::F32)?.exp()? * -1.0)?;
        Ok(Self {
            in_proj_qkv,
            in_proj_z,
            in_proj_b,
            in_proj_a,
            out_proj,
            conv_weight,
            dt_bias: dt_bias_f,
            neg_a,
            norm_weight,
            norm_eps: cfg.rms_norm_eps,
            num_v_heads: num_v,
            num_k_heads: num_k,
            head_k_dim: hk,
            head_v_dim: hv,
            key_dim,
            value_dim,
            conv_kernel,
            conv_dim,
        })
    }

    pub fn forward(&self, hidden: &Tensor) -> Result<Tensor> {
        let (batch, seq_len, _) = hidden.dims3()?;
        let hs = hidden.contiguous()?;
        let dtype = hs.dtype();

        let mixed = self.in_proj_qkv.forward(&hs)?.transpose(1, 2)?;
        let z = self
            .in_proj_z
            .forward(&hs)?
            .reshape((batch, seq_len, (), self.head_v_dim))?;
        let b = self.in_proj_b.forward(&hs)?;
        let a = self.in_proj_a.forward(&hs)?;

        let pad = self.conv_kernel - 1;
        let padding =
            Tensor::zeros((batch, self.conv_dim, pad), mixed.dtype(), mixed.device())?;
        let padded = Tensor::cat(&[&padding, &mixed], 2)?;
        let conv_out = padded.conv1d(&self.conv_weight, 0, 1, 1, self.conv_dim)?;
        let mixed = candle_nn::ops::silu(&conv_out)?.transpose(1, 2)?;

        let q = mixed.narrow(D::Minus1, 0, self.key_dim)?;
        let k = mixed.narrow(D::Minus1, self.key_dim, self.key_dim)?;
        let v = mixed.narrow(D::Minus1, self.key_dim * 2, self.value_dim)?;

        let q = q.reshape((batch, seq_len, (), self.head_k_dim))?;
        let k = k.reshape((batch, seq_len, (), self.head_k_dim))?;
        let v = v.reshape((batch, seq_len, (), self.head_v_dim))?;

        let beta = candle_nn::ops::sigmoid(&b)?;
        let g = {
            let a_f = a.to_dtype(DType::F32)?;
            let a_plus = a_f.broadcast_add(&self.dt_bias)?;
            let softplus = (a_plus.exp()? + 1.0)?.log()?;
            self.neg_a.broadcast_mul(&softplus)?
        };

        let repeat_n = self.num_v_heads / self.num_k_heads;
        let q = repeat_interleave(&q, repeat_n, 2)?;
        let k = repeat_interleave(&k, repeat_n, 2)?;

        let (core, _) =
            recurrent_gated_delta(&q, &k, &v, &g, &beta, self.num_v_heads, self.head_k_dim)?;
        let core = core.to_dtype(dtype)?;
        let core = core.reshape(((), self.head_v_dim))?;
        let z_flat = z.reshape(((), self.head_v_dim))?;
        let core = rms_norm_gated(&core, &z_flat, &self.norm_weight, self.norm_eps)?;
        let core = core.reshape((batch, seq_len, ()))?;
        self.out_proj.forward(&core)
    }
}

fn recurrent_gated_delta(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    num_heads: usize,
    k_head_dim: usize,
) -> Result<(Tensor, Tensor)> {
    let query = l2_norm(query)?;
    let key = l2_norm(key)?;
    let query = query.transpose(1, 2)?;
    let key = key.transpose(1, 2)?;
    let value = value.transpose(1, 2)?;
    let beta = beta.transpose(1, 2)?;
    let g = g.transpose(1, 2)?;

    let (batch, heads, seq_len, _) = key.dims4()?;
    let v_head_dim = value.dim(3)?;
    let scale = 1.0 / (query.dim(3)? as f64).sqrt();
    let query = (query * scale)?;

    let mut state = Tensor::zeros(
        (batch, heads, k_head_dim, v_head_dim),
        DType::F32,
        query.device(),
    )?;
    let q_f = query.to_dtype(DType::F32)?;
    let k_f = key.to_dtype(DType::F32)?;
    let v_f = value.to_dtype(DType::F32)?;
    let g_exp = g.to_dtype(DType::F32)?.exp()?.unsqueeze(3)?;
    let beta_f = beta.to_dtype(DType::F32)?.unsqueeze(3)?;

    let mut outs = Vec::with_capacity(seq_len);
    for i in 0..seq_len {
        let q_t = q_f.narrow(2, i, 1)?;
        let k_t = k_f.narrow(2, i, 1)?;
        let v_t = v_f.narrow(2, i, 1)?;
        let g_t = g_exp.narrow(2, i, 1)?;
        let beta_t = beta_f.narrow(2, i, 1)?;
        state = state.broadcast_mul(&g_t)?;
        let kv = k_t.matmul(&state)?;
        let delta = (&v_t - &kv)?.broadcast_mul(&beta_t)?;
        let dk = k_t.transpose(2, 3)?.matmul(&delta)?;
        state = (&state + &dk)?;
        outs.push(q_t.matmul(&state)?);
    }
    let core = Tensor::cat(&outs, 2)?.transpose(1, 2)?;
    let _ = num_heads;
    Ok((core, state))
}