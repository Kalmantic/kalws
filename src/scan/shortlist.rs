//! Magnitude-only and random shortlists used as knockout controls.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use super::peak_heap::{parse_layer, push_topk, HeapItem};
use super::peakweights::CriticalWeight;
use crate::error::Result;
use crate::model::CausalLm;

/// Magnitude-only shortlist: top-K by |weight|, ignoring activations.
pub fn magnitude_shortlist(model: &dyn CausalLm, top_k: usize) -> Result<Vec<CriticalWeight>> {
    let mut heap: BinaryHeap<HeapItem> = BinaryHeap::new();
    for name in model.scored_tensors() {
        let (rows, cols) = model.tensor_shape(&name)?;
        let weights = model.tensor_f32(&name)?;
        for r in 0..rows {
            for c in 0..cols {
                let value = weights[r * cols + c];
                push_topk(
                    &mut heap,
                    HeapItem {
                        score: value.abs(),
                        tensor: name.clone(),
                        row: r,
                        col: c,
                        value,
                    },
                    top_k,
                );
            }
        }
    }
    let mut items: Vec<_> = heap.into_vec();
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

/// Random shortlist of the same size, sampled from scored tensors.
pub fn random_shortlist(
    model: &dyn CausalLm,
    top_k: usize,
    seed: u64,
) -> Result<Vec<CriticalWeight>> {
    use rand::{Rng, SeedableRng};
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let names = model.scored_tensors();
    let mut out = Vec::with_capacity(top_k);
    for i in 0..top_k {
        let name = &names[rng.gen_range(0..names.len())];
        let (rows, cols) = model.tensor_shape(name)?;
        let row = rng.gen_range(0..rows);
        let col = rng.gen_range(0..cols);
        let value = model.get_weight(name, row, col)?;
        out.push(CriticalWeight {
            rank: i + 1,
            layer: parse_layer(name),
            tensor: name.clone(),
            row,
            col,
            value,
            score: value.abs(),
        });
    }
    Ok(out)
}
