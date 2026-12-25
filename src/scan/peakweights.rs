//! PeakWeights scoring: score = |weight| × |max activation| of the input feature.
//!
//! This matches the Python package `peakweights`:
//!   max_a[j] = max over tokens of |x[t, j]|
//!   score[i, j] = |W[i, j]| * max_a[j]
//! Dummy input is the synthetic string "0 1 2 ... 15". Extra generic prompts
//! only raise the per-feature max; they never replace that dummy pass.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use serde::{Deserialize, Serialize};

use super::peak_heap::{parse_layer, push_topk, score_tensor, HeapItem};
use crate::error::Result;
use crate::eval::{default_generic_prompts, encode, load_tokenizer};
use crate::model::weights::ActivationCapture;
use crate::model::CausalLm;

/// One critical weight in the scan output.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CriticalWeight {
    pub rank: usize,
    pub layer: Option<usize>,
    pub tensor: String,
    pub row: usize,
    pub col: usize,
    pub value: f32,
    pub score: f32,
}

/// Run the data-free PeakWeights pass and return the top-K weights.
pub fn find_peak_weights(
    model: &mut dyn CausalLm,
    model_dir: &std::path::Path,
    top_k: usize,
    extra_prompts: &[String],
) -> Result<(Vec<CriticalWeight>, ActivationCapture)> {
    let tokenizer = load_tokenizer(model_dir)?;
    let mut prompts = default_generic_prompts();
    prompts.extend(extra_prompts.iter().cloned());

    let mut capture = ActivationCapture::default();
    for prompt in &prompts {
        let ids = encode(&tokenizer, prompt, 64)?;
        let _ = model.forward_capture(&ids, &mut capture)?;
    }

    let ranked = rank_from_capture(model, &capture, top_k)?;
    Ok((ranked, capture))
}

/// Capture max |activation| for each prompt, then rank PeakWeights.
pub fn capture_prompts(
    model: &mut dyn CausalLm,
    model_dir: &std::path::Path,
    prompts: &[String],
    max_tokens: usize,
) -> Result<ActivationCapture> {
    let tokenizer = load_tokenizer(model_dir)?;
    let mut capture = ActivationCapture::default();
    for prompt in prompts {
        if prompt.trim().is_empty() {
            continue;
        }
        let ids = encode(&tokenizer, prompt, max_tokens)?;
        let _ = model.forward_capture(&ids, &mut capture)?;
    }
    Ok(capture)
}

/// Rank weights from an existing activation capture.
pub fn rank_from_capture(
    model: &dyn CausalLm,
    capture: &ActivationCapture,
    top_k: usize,
) -> Result<Vec<CriticalWeight>> {
    let mut heap: BinaryHeap<HeapItem> = BinaryHeap::new();
    // Keep a few extra candidates per tensor, same idea as the Python top-64.
    let per_tensor = top_k.max(64);

    for name in model.scored_tensors() {
        let Some(max_a) = capture.max_abs.get(&name) else {
            continue;
        };
        let (rows, cols) = model.tensor_shape(&name)?;
        if cols != max_a.len() {
            continue;
        }
        let weights = model.tensor_f32(&name)?;
        let mut local = score_tensor(&weights, rows, cols, max_a, &name, per_tensor);
        for item in local.drain(..) {
            push_topk(&mut heap, item, top_k);
        }
    }

    let mut items: Vec<HeapItem> = heap.into_vec();
    items.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal));
    Ok(items
        .into_iter()
        .enumerate()
        .map(|(i, h)| CriticalWeight {
            rank: i + 1,
            layer: parse_layer(&h.tensor),
            tensor: h.tensor,
            row: h.row,
            col: h.col,
            value: h.value,
            score: h.score,
        })
        .collect())
}

/// Score one weight from a capture: |weight| * max |activation| of its input feature.
pub fn score_weight(
    model: &dyn CausalLm,
    capture: &ActivationCapture,
    tensor: &str,
    row: usize,
    col: usize,
) -> Result<f32> {
    let value = model.get_weight(tensor, row, col)?;
    let max_a = capture
        .max_abs
        .get(tensor)
        .and_then(|v| v.get(col).copied())
        .unwrap_or(0.0);
    Ok(peak_score(value, max_a))
}

/// Pure formula used by tests: |w| * |max_act|.
pub fn peak_score(weight: f32, max_act: f32) -> f32 {
    weight.abs() * max_act.abs()
}

pub use super::shortlist::{magnitude_shortlist, random_shortlist};
