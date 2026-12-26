//! Gated DeltaNet linear-attention block (text tower).

use candle_core::{D, DType, Tensor};

use super::config::TextConfig;
use super::delta_rule::recurrent_gated_delta;
use super::linear::Linear;
use super::norm::{repeat_interleave, rms_norm_gated};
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

    pub fn forward(
        &self,
        hidden: &Tensor,
        capture: &mut Option<&mut crate::model::weights::ActivationCapture>,
    ) -> Result<Tensor> {
        // PeakWeights and eval pass [seq, hidden]. DeltaNet math is written for [batch, seq, hidden].
        let squeezed = hidden.dims().len() == 2;
        let hs = if squeezed {
            hidden.unsqueeze(0)?
        } else {
            hidden.clone()
        };
        let out = self.forward3(&hs, capture)?;
        if squeezed {
            Ok(out.squeeze(0)?)
        } else {
            Ok(out)
        }
    }

    fn forward3(
        &self,
        hidden: &Tensor,
        capture: &mut Option<&mut crate::model::weights::ActivationCapture>,
    ) -> Result<Tensor> {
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
        if let Some(cap) = capture.as_mut() {
            cap.observe(&self.out_proj.name, &core)?;
        }
        self.out_proj.forward(&core)
    }
}