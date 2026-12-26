//! Deterministic mock editor used when no OpenRouter key is set.

use super::guard::ProtectSet;
use super::proposal::{LowRankEdit, Proposal, Rank1Edit, SparseEdit};
use crate::error::Result;
use crate::model::CausalLm;
use crate::scan::map::KwsMap;

/// Propose sparse, then rank-1, then stop. Blind mode skips map-based sparse.
pub fn mock_proposal(
    model: &dyn CausalLm,
    map_path: Option<&std::path::Path>,
    guard: &ProtectSet,
    iter: usize,
    blind: bool,
) -> Result<Proposal> {
    match iter {
        0 if !blind => sparse_nudge(model, map_path, guard),
        0 => rank1_nudge(model, guard),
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
    let (name, rows, cols, row) = pick_tensor(model, guard)?;
    let mut u = vec![0.0f32; rows];
    let mut v = vec![0.0f32; cols];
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

fn rank1_nudge(model: &dyn CausalLm, guard: &ProtectSet) -> Result<Proposal> {
    let (name, rows, cols, row) = pick_tensor(model, guard)?;
    let mut u = vec![0.0f32; rows];
    let mut v = vec![0.0f32; cols];
    u[row] = 1.0;
    v[cols.saturating_sub(1)] = 1.0;
    Ok(Proposal::Rank1 {
        edits: vec![Rank1Edit {
            tensor: name,
            scale: -1e-4,
            u,
            v,
        }],
    })
}

fn pick_tensor(
    model: &dyn CausalLm,
    guard: &ProtectSet,
) -> Result<(String, usize, usize, usize)> {
    let names = model.scored_tensors();
    let name = names
        .iter()
        .find(|n| n.contains("down_proj"))
        .cloned()
        .or_else(|| names.first().cloned())
        .unwrap_or_else(|| "lm_head.weight".into());
    let (rows, cols) = model.tensor_shape(&name)?;
    let row = (0..rows)
        .find(|r| (0..cols).all(|c| !guard.contains(&name, *r, c)))
        .unwrap_or(rows.saturating_sub(1));
    Ok((name, rows, cols, row))
}
