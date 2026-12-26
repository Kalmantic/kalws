//! Turn accepted in-memory edits into one patch directory.

use std::collections::BTreeMap;
use std::path::Path;

use super::build::{make_lowrank_dir, make_rank1_dir, make_sparse_dir};
use super::manifest::LoadedPatch;
use super::proposal::{Proposal, Rank1Edit};
use crate::error::Result;
use crate::model::CausalLm;

/// Build a patch from the original checkpoint and the live edited model.
/// One accepted low-rank edit is stored with its factors.
/// Rank-one proposals keep their factors for the matched random control.
/// Mixed or sparse edits become a sparse net delta of every changed index.
pub fn compose_patch(
    model_dir: &Path,
    base_hash: String,
    model: &dyn CausalLm,
    accepted: &[Proposal],
) -> Result<LoadedPatch> {
    if accepted.len() == 1 {
        if let Proposal::LowRank { edit } = &accepted[0] {
            return make_lowrank_dir(model_dir, base_hash, edit);
        }
        if let Proposal::Rank1 { edits } = &accepted[0] {
            return make_rank1_dir(model_dir, base_hash, edits);
        }
    }
    // Several accepted Rank1 proposals: merge into one rank1 patch.
    if !accepted.is_empty() && accepted.iter().all(|p| matches!(p, Proposal::Rank1 { .. })) {
        let mut edits: Vec<Rank1Edit> = Vec::new();
        for p in accepted {
            if let Proposal::Rank1 { edits: e } = p {
                edits.extend(e.iter().cloned());
            }
        }
        return make_rank1_dir(model_dir, base_hash, &edits);
    }
    let mut edits = Vec::new();
    let mut seen: BTreeMap<(String, usize, usize), f32> = BTreeMap::new();
    for proposal in accepted {
        collect_changed(model, proposal, &mut seen)?;
    }
    for ((tensor, row, col), value) in seen {
        edits.push((tensor, row, col, value));
    }
    make_sparse_dir(model_dir, base_hash, &edits)
}

fn collect_changed(
    model: &dyn CausalLm,
    proposal: &Proposal,
    seen: &mut BTreeMap<(String, usize, usize), f32>,
) -> Result<()> {
    let names = match proposal {
        Proposal::Stop => return Ok(()),
        Proposal::Sparse { edits } => edits.iter().map(|e| e.tensor.clone()).collect::<Vec<_>>(),
        Proposal::LowRank { edit } => vec![edit.tensor.clone()],
        Proposal::Rank1 { edits } => {
            let mut names: Vec<String> = edits.iter().map(|e| e.tensor.clone()).collect();
            names.sort();
            names.dedup();
            names
        }
    };
    for name in names {
        let (rows, cols) = model.tensor_shape(&name)?;
        let live = model.tensor_f32(&name)?;
        for r in 0..rows {
            for c in 0..cols {
                seen.insert((name.clone(), r, c), live[r * cols + c]);
            }
        }
    }
    Ok(())
}
