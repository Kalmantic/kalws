//! Deterministic mock editor used when no OpenRouter key is set.

use super::guard::ProtectSet;
use super::proposal::{LowRankEdit, Proposal, SparseEdit};
use crate::error::Result;
use crate::model::CausalLm;
use crate::scan::map::KwsMap;

/// Propose one sparse edit, then one rank-1 edit, then stop.
pub fn mock_proposal(
    model: &dyn CausalLm,
    map_path: Option<&std::path::Path>,
    guard: &ProtectSet,
    iter: usize,
) -> Result<Proposal> {
    match iter {
        0 => sparse_nudge(model, map_path, guard),
        1 => lowrank_nudge(model, guard),
        _ => Ok(Proposal::Stop),
    }
}

fn sparse_nudge(
    model: &dyn CausalLm,
    map_path: Option<&std::path::Path>,
    guard: &ProtectSet,
) -> Result<Proposal> {
    if let Some(path) = map_path {
        let map = KwsMap::read(path)?;
        for w in map.weights.iter().rev() {
            if !guard.contains(&w.tensor, w.row, w.col) {
                let value = model.get_weight(&w.tensor, w.row, w.col)?;
                return Ok(Proposal::Sparse {
                    edits: vec![SparseEdit {
                        tensor: w.tensor.clone(),
                        row: w.row,
                        col: w.col,
                        value: value * 0.99,
                    }],
                });
            }
        }
    }
    // Fall back to a small change on the last column of the first scored tensor.
    let name = model
        .scored_tensors()
        .into_iter()
        .next()
        .unwrap_or_else(|| "lm_head.weight".into());
    let (rows, cols) = model.tensor_shape(&name)?;
    let row = rows.saturating_sub(1);
    let col = cols.saturating_sub(1);
    let value = model.get_weight(&name, row, col)?;
    Ok(Proposal::Sparse {
        edits: vec![SparseEdit {
            tensor: name,
            row,
            col,
            value: value * 0.99,
        }],
    })
}

fn lowrank_nudge(model: &dyn CausalLm, guard: &ProtectSet) -> Result<Proposal> {
    let names = model.scored_tensors();
    // Prefer a mid-size tensor so the rank-1 update stays cheap to score.
    let name = names
        .iter()
        .find(|n| n.contains("down_proj"))
        .cloned()
        .or_else(|| names.first().cloned())
        .unwrap_or_else(|| "lm_head.weight".into());
    let (rows, cols) = model.tensor_shape(&name)?;
    let mut u = vec![0.0f32; rows];
    let mut v = vec![0.0f32; cols];
    // Touch one unprotected row and one column with a tiny rank-1 step.
    let row = (0..rows)
        .find(|r| (0..cols).all(|c| !guard.contains(&name, *r, c)))
        .unwrap_or(rows.saturating_sub(1));
    u[row] = 1.0;
    v[cols.saturating_sub(1)] = 1.0;
    Ok(Proposal::LowRank {
        edit: LowRankEdit {
            tensor: name,
            rank: 1,
            scale: -1e-4,
            u,
            v,
        },
    })
}
