//! Named weight tensors and activation capture for PeakWeights.

use std::collections::HashMap;

use candle_core::{DType, Device, Tensor};

use crate::error::{KalwsError, Result};

/// Max |activation| of each input feature, keyed by tensor name.
#[derive(Default, Debug, Clone)]
pub struct ActivationCapture {
    pub max_abs: HashMap<String, Vec<f32>>,
}

impl ActivationCapture {
    /// Fold one linear (or lm_head) input into the running max.
    /// `input` is `[seq, in_features]` or `[batch, seq, in_features]`.
    pub fn observe(&mut self, name: &str, input: &Tensor) -> Result<()> {
        let flat = input.to_dtype(DType::F32)?.flatten_all()?;
        let dims = input.dims();
        let in_features = *dims
            .last()
            .ok_or_else(|| KalwsError::msg("activation has no last dim"))?;
        let data = flat.to_vec1::<f32>()?;
        if data.len() % in_features != 0 {
            return Err(KalwsError::msg(
                "activation size is not divisible by in_features",
            ));
        }
        let rows = data.len() / in_features;
        let slot = self
            .max_abs
            .entry(name.to_string())
            .or_insert_with(|| vec![0.0; in_features]);
        if slot.len() != in_features {
            return Err(KalwsError::msg(format!(
                "activation width changed for {name}: {} vs {in_features}",
                slot.len()
            )));
        }
        for r in 0..rows {
            for c in 0..in_features {
                let v = data[r * in_features + c].abs();
                if v > slot[c] {
                    slot[c] = v;
                }
            }
        }
        Ok(())
    }
}

/// Load one tensor from a mmap'd safetensors file and cast to f32 on `device`.
pub fn load_f32(st: &safetensors::SafeTensors<'_>, name: &str, device: &Device) -> Result<Tensor> {
    let view = st
        .tensor(name)
        .map_err(|e| KalwsError::msg(format!("missing tensor {name}: {e}")))?;
    let dtype = match view.dtype() {
        safetensors::Dtype::F32 => DType::F32,
        safetensors::Dtype::F16 => DType::F16,
        safetensors::Dtype::BF16 => DType::BF16,
        other => {
            return Err(KalwsError::msg(format!(
                "unsupported dtype {other:?} for {name}"
            )))
        }
    };
    let tensor = Tensor::from_raw_buffer(view.data(), dtype, view.shape(), device)?;
    Ok(tensor.to_dtype(DType::F32)?)
}

/// True if the safetensors file contains this name.
pub fn has_tensor(st: &safetensors::SafeTensors<'_>, name: &str) -> bool {
    st.tensor(name).is_ok()
}
