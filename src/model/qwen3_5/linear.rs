//! Named linear layers for PeakWeights scoring and edits.

use candle_core::Tensor;

use crate::error::Result;

/// One editable linear: weight `[out, in]`, same layout as PyTorch.
pub(super) struct Linear {
    pub name: String,
    pub weight: Tensor,
    pub bias: Option<Tensor>,
}

impl Linear {
    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let mut out = xs.matmul(&self.weight.t()?)?;
        if let Some(bias) = &self.bias {
            out = out.broadcast_add(bias)?;
        }
        Ok(out)
    }
}