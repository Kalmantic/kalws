//! Sequential gated-delta recurrence used by linear-attention layers.

use candle_core::{DType, Tensor};

use super::norm::l2_norm;
use crate::error::Result;

pub(super) fn recurrent_gated_delta(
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
