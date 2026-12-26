//! Mutable weights and CausalLm trait.

use candle_core::{IndexOp, Tensor};

use super::layers::{layer_linears, TokenMixer};
use super::linear::Linear;
use super::Qwen35Model;
use crate::error::{KalwsError, Result};
use crate::model::weights::ActivationCapture;
use crate::model::CausalLm;

impl Qwen35Model {
    fn linear_by_name(&mut self, name: &str) -> Result<&mut Linear> {
        for layer in &mut self.layers {
            for lin in [
                &mut layer.mlp.gate,
                &mut layer.mlp.up,
                &mut layer.mlp.down,
            ] {
                if lin.name == name {
                    return Ok(lin);
                }
            }
            match &mut layer.mixer {
                TokenMixer::Full(a) => {
                    for lin in [&mut a.q, &mut a.k, &mut a.v, &mut a.o] {
                        if lin.name == name {
                            return Ok(lin);
                        }
                    }
                }
                TokenMixer::Linear(d) => {
                    for lin in [
                        &mut d.in_proj_qkv,
                        &mut d.in_proj_z,
                        &mut d.in_proj_b,
                        &mut d.in_proj_a,
                        &mut d.out_proj,
                    ] {
                        if lin.name == name {
                            return Ok(lin);
                        }
                    }
                }
            }
        }
        Err(KalwsError::msg(format!("unknown tensor {name}")))
    }

    pub(super) fn weight_tensor(&self, name: &str) -> Result<&Tensor> {
        if name == "lm_head.weight" {
            return Ok(&self.lm_head);
        }
        if name == "model.language_model.embed_tokens.weight" {
            return Ok(&self.embed);
        }
        for layer in &self.layers {
            for lin in layer_linears(layer) {
                if lin.name == name {
                    return Ok(&lin.weight);
                }
            }
        }
        Err(KalwsError::msg(format!("unknown tensor {name}")))
    }

    fn replace_weight(&mut self, name: &str, tensor: Tensor) -> Result<()> {
        if name == "lm_head.weight" {
            self.lm_head = tensor.clone();
            if self.tied {
                self.embed = tensor;
            }
            return Ok(());
        }
        if name == "model.language_model.embed_tokens.weight" {
            self.embed = tensor.clone();
            if self.tied {
                self.lm_head = tensor;
            }
            return Ok(());
        }
        self.linear_by_name(name)?.weight = tensor;
        Ok(())
    }
}

impl CausalLm for Qwen35Model {
    fn forward_logits(&mut self, token_ids: &[u32]) -> Result<Tensor> {
        let mut capture = None;
        let hidden = self.hidden_states(token_ids, &mut capture)?;
        Ok(hidden.matmul(&self.lm_head.t()?)?)
    }

    fn forward_capture(
        &mut self,
        token_ids: &[u32],
        capture: &mut ActivationCapture,
    ) -> Result<Tensor> {
        let mut cap = Some(capture);
        let hidden = self.hidden_states(token_ids, &mut cap)?;
        Ok(hidden.matmul(&self.lm_head.t()?)?)
    }

    fn get_weight(&self, tensor: &str, row: usize, col: usize) -> Result<f32> {
        let w = self.weight_tensor(tensor)?;
        Ok(w.i((row, col))?.to_vec0::<f32>()?)
    }

    fn set_weight(&mut self, tensor: &str, row: usize, col: usize, value: f32) -> Result<()> {
        let w = self.weight_tensor(tensor)?.clone();
        let (rows, cols) = w.dims2()?;
        if row >= rows || col >= cols {
            return Err(KalwsError::msg("weight index out of range"));
        }
        let mut data = w.flatten_all()?.to_vec1::<f32>()?;
        data[row * cols + col] = value;
        let new = Tensor::from_vec(data, (rows, cols), &self.device)?;
        self.replace_weight(tensor, new)
    }

    fn zero_neuron(&mut self, tensor: &str, row: usize) -> Result<Vec<f32>> {
        let w = self.weight_tensor(tensor)?.clone();
        let (rows, cols) = w.dims2()?;
        if row >= rows {
            return Err(KalwsError::msg("neuron row out of range"));
        }
        let mut data = w.flatten_all()?.to_vec1::<f32>()?;
        let start = row * cols;
        let saved = data[start..start + cols].to_vec();
        for v in &mut data[start..start + cols] {
            *v = 0.0;
        }
        let new = Tensor::from_vec(data, (rows, cols), &self.device)?;
        self.replace_weight(tensor, new)?;
        Ok(saved)
    }

    fn restore_neuron(&mut self, tensor: &str, row: usize, values: &[f32]) -> Result<()> {
        let w = self.weight_tensor(tensor)?.clone();
        let (rows, cols) = w.dims2()?;
        if values.len() != cols {
            return Err(KalwsError::msg("neuron restore length mismatch"));
        }
        let mut data = w.flatten_all()?.to_vec1::<f32>()?;
        let start = row * cols;
        data[start..start + cols].copy_from_slice(values);
        let new = Tensor::from_vec(data, (rows, cols), &self.device)?;
        self.replace_weight(tensor, new)
    }

    fn scored_tensors(&self) -> Vec<String> {
        let mut names = Vec::new();
        for layer in &self.layers {
            for lin in layer_linears(layer) {
                names.push(lin.name.clone());
            }
        }
        names.push("lm_head.weight".into());
        names
    }

    fn tensor_shape(&self, tensor: &str) -> Result<(usize, usize)> {
        Ok(self.weight_tensor(tensor)?.dims2()?)
    }

    fn tensor_f32(&self, tensor: &str) -> Result<Vec<f32>> {
        Ok(self
            .weight_tensor(tensor)?
            .flatten_all()?
            .to_vec1::<f32>()?)
    }

    fn set_tensor_f32(&mut self, tensor: &str, data: &[f32]) -> Result<()> {
        let (rows, cols) = self.weight_tensor(tensor)?.dims2()?;
        if data.len() != rows * cols {
            return Err(KalwsError::msg("tensor write length mismatch"));
        }
        let new = Tensor::from_vec(data.to_vec(), (rows, cols), &self.device)?;
        self.replace_weight(tensor, new)
    }

    fn device(&self) -> &candle_core::Device {
        &self.device
    }

    fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }
}
