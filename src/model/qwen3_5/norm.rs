//! Qwen3.5 RMSNorm adds 1 to the learned scale (HF differs from stock Qwen2).

use candle_core::{D, DType, Device, Tensor};

use crate::error::Result;

pub(super) struct RmsNorm {
    pub weight: Tensor,
    eps: f64,
}

impl RmsNorm {
    pub fn from_weight(weight: Tensor, eps: f64) -> Self {
        Self { weight, eps }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x_dtype = x.dtype();
        let internal = match x_dtype {
            DType::F16 | DType::BF16 => DType::F32,
            d => d,
        };
        let hs = x.to_dtype(internal)?;
        let variance = hs.sqr()?.mean_keepdim(D::Minus1)?;
        let hs = hs.broadcast_mul(&(&variance + self.eps)?.sqrt()?.recip()?)?;
        let scale = (&self.weight.to_dtype(internal)? + 1.0)?;
        Ok(hs.broadcast_mul(&scale)?.to_dtype(x_dtype)?)
    }
}

/// Head-local norm inside linear-attention (gated).
pub(super) fn rms_norm_gated(
    hidden: &Tensor,
    gate: &Tensor,
    weight: &Tensor,
    eps: f64,
) -> Result<Tensor> {
    let input_dtype = hidden.dtype();
    let hs = hidden.to_dtype(DType::F32)?;
    let variance = hs.sqr()?.mean_keepdim(D::Minus1)?;
    let hs = hs.broadcast_mul(&(&variance + eps)?.sqrt()?.recip()?)?;
    let hs = hs.broadcast_mul(&weight.to_dtype(DType::F32)?)?;
    let hs = hs.to_dtype(input_dtype)?;
    let gate_silu = candle_nn::ops::silu(&gate.to_dtype(DType::F32)?)?.to_dtype(input_dtype)?;
    Ok(hs.broadcast_mul(&gate_silu)?)
}

pub(super) fn l2_norm(x: &Tensor) -> Result<Tensor> {
    let inv = (x.sqr()?.sum_keepdim(D::Minus1)? + 1e-6)?.sqrt()?.recip()?;
    Ok(x.broadcast_mul(&inv)?)
}

pub(super) fn repeat_interleave(x: &Tensor, n: usize, dim: usize) -> Result<Tensor> {
    if n == 1 {
        return Ok(x.clone());
    }
    let mut dims = x.dims().to_vec();
    dims.insert(dim + 1, n);
    let expanded = x.unsqueeze(dim + 1)?.broadcast_as(dims.as_slice())?;
    let mut final_dims = x.dims().to_vec();
    final_dims[dim] *= n;
    Ok(expanded.reshape(final_dims.as_slice())?)
}

#[allow(dead_code)]
pub(super) fn zeros_like_shape(dims: &[usize], device: &Device) -> Result<Tensor> {
    Tensor::zeros(dims, DType::F32, device).map_err(Into::into)
}