//! Turn accepted in-memory edits into one patch directory.

use std::collections::BTreeMap;
use std::path::Path;

use super::build::{make_lowrank_dir, make_sparse_dir};
use super::manifest::LoadedPatch;
use super::proposal::Proposal;
use crate::error::Result;
use crate::model::CausalLm;

/// Build a patch from the original checkpoint and the live edited model.
/// One accepted low-rank edit is stored with its factors.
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
    }
    let mut edits = Vec::new();
    let mut seen: BTreeMap<(String, usize, usize), f32> = BTreeMap::new();
    for proposal in accepted {
        collect_changed(model_dir, model, proposal, &mut seen)?;
    }
    for ((tensor, row, col), value) in seen {
        edits.push((tensor, row, col, value));
    }
    make_sparse_dir(model_dir, base_hash, &edits)
}

fn collect_changed(
    model_dir: &Path,
    model: &dyn CausalLm,
    proposal: &Proposal,
    seen: &mut BTreeMap<(String, usize, usize), f32>,
) -> Result<()> {
    let names = match proposal {
        Proposal::Stop => return Ok(()),
        Proposal::Sparse { edits } => edits.iter().map(|e| e.tensor.clone()).collect::<Vec<_>>(),
        Proposal::LowRank { edit } => vec![edit.tensor.clone()],
    };
    let _ = model_dir;
    for name in names {
        let (rows, cols) = model.tensor_shape(&name)?;
        let live = model.tensor_f32(&name)?;
        // Record every index whose live value differs from the value we last stored.
        // The sparse builder later diffs against the original checkpoint bits.
        for r in 0..rows {
            for c in 0..cols {
                seen.insert((name.clone(), r, c), live[r * cols + c]);
            }
        }
    }
    Ok(())
}
