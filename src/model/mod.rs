//! Model loading and inference.
//!
//! Phase 1 implements Qwen2 (used by Qwen2.5). The trait below is the
//! hook for later architectures, including looped transformers.

pub mod qwen2;
pub mod weights;

use candle_core::{Device, Tensor};

use crate::error::Result;

/// A causal LM that kalws can score, knock out, and evaluate.
pub trait CausalLm {
    /// Token ids in, logits `[seq, vocab]` out. No KV cache; each call is a full prefill.
    fn forward_logits(&mut self, token_ids: &[u32]) -> Result<Tensor>;

    /// Same as `forward_logits`, but also record max |activation| per linear input feature.
    fn forward_capture(
        &mut self,
        token_ids: &[u32],
        capture: &mut weights::ActivationCapture,
    ) -> Result<Tensor>;

    /// Read one scalar weight.
    fn get_weight(&self, tensor: &str, row: usize, col: usize) -> Result<f32>;

    /// Write one scalar weight. Used by knockout and, later, surge apply on a live model.
    fn set_weight(&mut self, tensor: &str, row: usize, col: usize, value: f32) -> Result<()>;

    /// Zero a whole output neuron (one row of a weight matrix).
    fn zero_neuron(&mut self, tensor: &str, row: usize) -> Result<Vec<f32>>;

    /// Restore a previously saved neuron row.
    fn restore_neuron(&mut self, tensor: &str, row: usize, values: &[f32]) -> Result<()>;

    /// Names of 2-D weight tensors that PeakWeights scores.
    fn scored_tensors(&self) -> Vec<String>;

    /// Shape `[rows, cols]` of a scored tensor.
    fn tensor_shape(&self, tensor: &str) -> Result<(usize, usize)>;

    /// Copy of a scored tensor as row-major f32.
    fn tensor_f32(&self, tensor: &str) -> Result<Vec<f32>>;

    /// Replace a whole scored tensor from row-major f32 values.
    fn set_tensor_f32(&mut self, tensor: &str, data: &[f32]) -> Result<()>;

    fn device(&self) -> &Device;
    fn vocab_size(&self) -> usize;
}

/// Pick a device. CPU is the default. Metal is used only with `--features metal`.
pub fn select_device(prefer_metal: bool) -> Result<Device> {
    #[cfg(feature = "metal")]
    {
        if prefer_metal {
            return Ok(Device::new_metal(0)?);
        }
    }
    let _ = prefer_metal;
    Ok(Device::Cpu)
}
