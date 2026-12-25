//! PeakWeights scoring: score = |weight| × |max activation| of the input feature.
//!
//! This matches the Python package `peakweights`:
//!   max_a[j] = max over tokens of |x[t, j]|
//!   score[i, j] = |W[i, j]| * max_a[j]
//! Dummy input is the synthetic string "0 1 2 ... 15". Extra generic prompts
//! only raise the per-feature max; they never replace that dummy pass.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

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

/// Heap entry. Min-heap by score so the smallest of the top-K sits on top.
#[derive(Clone)]
pub(in crate::scan) struct HeapItem {
    pub(in crate::scan) score: f32,
    pub(in crate::scan) tensor: String,
    pub(in crate::scan) row: usize,
    pub(in crate::scan) col: usize,
    pub(in crate::scan) value: f32,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.score == other.score
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse so BinaryHeap pops the lowest score.
        other
            .score
            .partial_cmp(&self.score)
            .unwrap_or(Ordering::Equal)
    }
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
    let ranked = items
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
        .collect();
    Ok((ranked, capture))
}

fn score_tensor(
    weights: &[f32],
    rows: usize,
    cols: usize,
    max_a: &[f32],
    name: &str,
    keep: usize,
) -> Vec<HeapItem> {
    // Score rows in parallel. Each row keeps its own small top list.
    let mut per_row: Vec<Vec<HeapItem>> = (0..rows)
        .into_par_iter()
        .map(|r| {
            let mut best: Vec<HeapItem> = Vec::new();
            for c in 0..cols {
                let value = weights[r * cols + c];
                let score = value.abs() * max_a[c];
                let item = HeapItem {
                    score,
                    tensor: name.to_string(),
                    row: r,
                    col: c,
                    value,
                };
                insert_local(&mut best, item, keep);
            }
            best
        })
        .collect();
    let mut merged = Vec::new();
    for mut row in per_row.drain(..) {
        merged.append(&mut row);
    }
    merged.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal));
    merged.truncate(keep);
    merged
}

fn insert_local(best: &mut Vec<HeapItem>, item: HeapItem, keep: usize) {
    if best.len() < keep {
        best.push(item);
        return;
    }
    if let Some((idx, min)) = best
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.score.partial_cmp(&b.1.score).unwrap_or(Ordering::Equal))
    {
        if item.score > min.score {
            best[idx] = item;
        }
    }
}

pub(in crate::scan) fn push_topk(heap: &mut BinaryHeap<HeapItem>, item: HeapItem, top_k: usize) {
    if heap.len() < top_k {
        heap.push(item);
    } else if let Some(smallest) = heap.peek() {
        if item.score > smallest.score {
            heap.pop();
            heap.push(item);
        }
    }
}

pub(in crate::scan) fn parse_layer(tensor: &str) -> Option<usize> {
    let parts: Vec<&str> = tensor.split('.').collect();
    parts.windows(2).find_map(|w| {
        if w[0] == "layers" {
            w[1].parse().ok()
        } else {
            None
        }
    })
}

/// Pure formula used by tests: |w| * |max_act|.
pub fn peak_score(weight: f32, max_act: f32) -> f32 {
    weight.abs() * max_act.abs()
}

pub use super::shortlist::{magnitude_shortlist, random_shortlist};
