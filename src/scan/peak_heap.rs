//! Heap helpers used to keep a global PeakWeights top-K.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use rayon::prelude::*;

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

/// Score one tensor and keep a local top list before the global heap.
pub(in crate::scan) fn score_tensor(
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
