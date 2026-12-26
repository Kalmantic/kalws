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
    /// Matmul that accepts `[..., in]` (Candle's bare matmul rejects 3D × 2D).
    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let in_dim = self.weight.dim(1)?;
        let out_dim = self.weight.dim(0)?;
        let dims = xs.dims().to_vec();
        if *dims.last().unwrap_or(&0) != in_dim {
            return Err(crate::error::KalwsError::msg(format!(
                "linear {}: last dim {} != weight in {}",
                self.name,
                dims.last().unwrap_or(&0),
                in_dim
            )));
        }
        let flat = if dims.len() == 2 {
            xs.clone()
        } else {
            let rows = xs.elem_count() / in_dim;
            xs.reshape((rows, in_dim))?
        };
        let mut out = flat.matmul(&self.weight.t()?)?;
        if let Some(bias) = &self.bias {
            out = out.broadcast_add(bias)?;
        }
        if dims.len() == 2 {
            Ok(out)
        } else {
            let mut shaped = dims;
            *shaped.last_mut().unwrap() = out_dim;
            Ok(out.reshape(shaped)?)
        }
    }
}