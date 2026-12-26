//! Model loading and inference.

pub mod qwen2;
pub mod qwen3_5;
pub mod weights;

use std::path::Path;

use candle_core::Device;

use crate::error::Result;

/// A causal LM that kalws can score, knock out, and evaluate.
pub trait CausalLm {
    fn forward_logits(
        &mut self,
        token_ids: &[u32],
    ) -> Result<candle_core::Tensor>;

    fn forward_capture(
        &mut self,
        token_ids: &[u32],
        capture: &mut weights::ActivationCapture,
    ) -> Result<candle_core::Tensor>;

    fn get_weight(&self, tensor: &str, row: usize, col: usize) -> Result<f32>;
    fn set_weight(&mut self, tensor: &str, row: usize, col: usize, value: f32) -> Result<()>;
    fn zero_neuron(&mut self, tensor: &str, row: usize) -> Result<Vec<f32>>;
    fn restore_neuron(&mut self, tensor: &str, row: usize, values: &[f32]) -> Result<()>;
    fn scored_tensors(&self) -> Vec<String>;
    fn tensor_shape(&self, tensor: &str) -> Result<(usize, usize)>;
    fn tensor_f32(&self, tensor: &str) -> Result<Vec<f32>>;
    fn set_tensor_f32(&mut self, tensor: &str, data: &[f32]) -> Result<()>;
    fn device(&self) -> &Device;
    fn vocab_size(&self) -> usize;
}

impl CausalLm for Box<dyn CausalLm> {
    fn forward_logits(&mut self, token_ids: &[u32]) -> Result<candle_core::Tensor> {
        (**self).forward_logits(token_ids)
    }
    fn forward_capture(
        &mut self,
        token_ids: &[u32],
        capture: &mut weights::ActivationCapture,
    ) -> Result<candle_core::Tensor> {
        (**self).forward_capture(token_ids, capture)
    }
    fn get_weight(&self, tensor: &str, row: usize, col: usize) -> Result<f32> {
        (**self).get_weight(tensor, row, col)
    }
    fn set_weight(&mut self, tensor: &str, row: usize, col: usize, value: f32) -> Result<()> {
        (**self).set_weight(tensor, row, col, value)
    }
    fn zero_neuron(&mut self, tensor: &str, row: usize) -> Result<Vec<f32>> {
        (**self).zero_neuron(tensor, row)
    }
    fn restore_neuron(&mut self, tensor: &str, row: usize, values: &[f32]) -> Result<()> {
        (**self).restore_neuron(tensor, row, values)
    }
    fn scored_tensors(&self) -> Vec<String> {
        (**self).scored_tensors()
    }
    fn tensor_shape(&self, tensor: &str) -> Result<(usize, usize)> {
        (**self).tensor_shape(tensor)
    }
    fn tensor_f32(&self, tensor: &str) -> Result<Vec<f32>> {
        (**self).tensor_f32(tensor)
    }
    fn set_tensor_f32(&mut self, tensor: &str, data: &[f32]) -> Result<()> {
        (**self).set_tensor_f32(tensor, data)
    }
    fn device(&self) -> &Device {
        (**self).device()
    }
    fn vocab_size(&self) -> usize {
        (**self).vocab_size()
    }
}

/// Pick CPU, optional CUDA (`KALWS_CUDA=1`), or Metal when requested.
pub fn select_device(prefer_metal: bool) -> Result<Device> {
    #[cfg(feature = "cuda")]
    {
        if std::env::var("KALWS_CUDA").ok().as_deref() == Some("1") {
            return Ok(Device::new_cuda(0)?);
        }
    }
    #[cfg(feature = "metal")]
    {
        if prefer_metal {
            return Ok(Device::new_metal(0)?);
        }
    }
    let _ = prefer_metal;
    Ok(Device::Cpu)
}

/// True when config.json describes a Qwen3.5 hybrid checkpoint (text tower).
pub fn is_qwen35_config(dir: &Path) -> Result<bool> {
    let text = std::fs::read_to_string(dir.join("config.json"))?;
    let v: serde_json::Value = serde_json::from_str(&text)?;
    if v.get("text_config").is_some() {
        return Ok(true);
    }
    if v.get("model_type").and_then(|t| t.as_str()) == Some("qwen3_5") {
        return Ok(true);
    }
    if let Some(arr) = v.get("architectures").and_then(|a| a.as_array()) {
        for item in arr {
            if item
                .as_str()
                .is_some_and(|s| s.contains("Qwen3_5") || s.contains("Qwen3.5"))
            {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Load the instrumented causal LM matching `config.json`.
pub fn load_causal_lm(dir: &Path, device: Device) -> Result<Box<dyn CausalLm>> {
    if is_qwen35_config(dir)? {
        Ok(Box::new(qwen3_5::Qwen35Model::load(dir, device)?))
    } else {
        Ok(Box::new(qwen2::Qwen2Model::load(dir, device)?))
    }
}

#[cfg(test)]
mod tests {
    use super::is_qwen35_config;
    use tempfile::tempdir;

    #[test]
    fn detects_qwen35_by_text_config() {
        let dir = tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"qwen3_5","text_config":{"hidden_size":1}}"#,
        )
        .unwrap();
        assert!(is_qwen35_config(dir.path()).unwrap());
    }

    #[test]
    fn detects_qwen2_flat_config() {
        let dir = tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"qwen2","hidden_size":896}"#,
        )
        .unwrap();
        assert!(!is_qwen35_config(dir.path()).unwrap());
    }
}