//! PeakWeights no-touch guard. Top-K critical weights stay frozen.

use std::collections::HashSet;

use super::proposal::{LowRankEdit, Proposal, SparseEdit};
use crate::error::Result;
use crate::model::CausalLm;
use crate::scan::map::KwsMap;
use crate::scan::peakweights::find_peak_weights;

/// Set of `(tensor, row, col)` that surge must not change.
#[derive(Debug, Clone, Default)]
pub struct ProtectSet {
    pub keys: HashSet<(String, usize, usize)>,
}

impl ProtectSet {
    pub fn contains(&self, tensor: &str, row: usize, col: usize) -> bool {
        self.keys.contains(&(tensor.to_string(), row, col))
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }
}

/// Build the protect set from a map, or by scoring PeakWeights if no map is given.
pub fn load_protect(
    model: &mut dyn CausalLm,
    model_dir: &std::path::Path,
    map_path: Option<&std::path::Path>,
    protect_top: usize,
) -> Result<ProtectSet> {
    if protect_top == 0 {
        return Ok(ProtectSet::default());
    }
    let weights = if let Some(path) = map_path {
        let map = KwsMap::read(path)?;
        if !map.skill_weights.is_empty() {
            map.skill_weights
                .into_iter()
                .take(protect_top)
                .map(|w| (w.tensor, w.row, w.col))
                .collect::<Vec<_>>()
        } else {
            map.weights
                .into_iter()
                .take(protect_top)
                .map(|w| (w.tensor, w.row, w.col))
                .collect()
        }
    } else {
        let (peak, _) = find_peak_weights(model, model_dir, protect_top, &[])?;
        peak.into_iter()
            .map(|w| (w.tensor, w.row, w.col))
            .collect()
    };
    Ok(ProtectSet {
        keys: weights.into_iter().collect(),
    })
}

/// True if this proposal would change any protected weight.
pub fn proposal_touches(model: &dyn CausalLm, proposal: &Proposal, guard: &ProtectSet) -> Result<bool> {
    if guard.is_empty() {
        return Ok(false);
    }
    match proposal {
        Proposal::Stop => Ok(false),
        Proposal::Sparse { edits } => Ok(edits.iter().any(|e| sparse_hits(e, guard))),
        Proposal::LowRank { edit } => lowrank_hits(model, edit, guard),
    }
}

fn sparse_hits(edit: &SparseEdit, guard: &ProtectSet) -> bool {
    guard.contains(&edit.tensor, edit.row, edit.col)
}

fn lowrank_hits(model: &dyn CausalLm, edit: &LowRankEdit, guard: &ProtectSet) -> Result<bool> {
    let (rows, cols) = model.tensor_shape(&edit.tensor)?;
    for (tensor, row, col) in &guard.keys {
        if tensor != &edit.tensor || *row >= rows || *col >= cols {
            continue;
        }
        let mut delta = 0.0f32;
        for r in 0..edit.rank {
            let u = edit.u.get(row * edit.rank + r).copied().unwrap_or(0.0);
            let v = edit.v.get(col * edit.rank + r).copied().unwrap_or(0.0);
            delta += edit.scale * u * v;
        }
        if delta.abs() > 0.0 {
            return Ok(true);
        }
    }
    Ok(false)
}
