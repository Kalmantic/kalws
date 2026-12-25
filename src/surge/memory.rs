//! Apply or roll back a proposal on a live model.

use std::collections::BTreeMap;

use super::lowrank::apply_lowrank;
use super::proposal::Proposal;
use crate::error::{KalwsError, Result};
use crate::model::CausalLm;

/// Saved tensors so a rejected proposal can be restored exactly.
#[derive(Debug, Clone, Default)]
pub struct Snapshot {
    pub tensors: BTreeMap<String, Vec<f32>>,
}

/// Save every tensor the proposal will touch.
pub fn snapshot(model: &dyn CausalLm, proposal: &Proposal) -> Result<Snapshot> {
    let mut snap = Snapshot::default();
    for name in touched_tensors(proposal) {
        snap.tensors.insert(name.clone(), model.tensor_f32(&name)?);
    }
    Ok(snap)
}

/// Restore tensors from a snapshot.
pub fn restore(model: &mut dyn CausalLm, snap: &Snapshot) -> Result<()> {
    for (name, data) in &snap.tensors {
        model.set_tensor_f32(name, data)?;
    }
    Ok(())
}

/// Apply a proposal in memory.
pub fn apply_proposal(model: &mut dyn CausalLm, proposal: &Proposal) -> Result<()> {
    match proposal {
        Proposal::Stop => Ok(()),
        Proposal::Sparse { edits } => {
            for e in edits {
                model.set_weight(&e.tensor, e.row, e.col, e.value)?;
            }
            Ok(())
        }
        Proposal::LowRank { edit } => {
            let (rows, cols) = model.tensor_shape(&edit.tensor)?;
            let mut data = model.tensor_f32(&edit.tensor)?;
            apply_lowrank(
                &mut data,
                rows,
                cols,
                edit.rank,
                edit.scale,
                &edit.u,
                &edit.v,
            )?;
            model.set_tensor_f32(&edit.tensor, &data)
        }
    }
}

fn touched_tensors(proposal: &Proposal) -> Vec<String> {
    match proposal {
        Proposal::Stop => Vec::new(),
        Proposal::Sparse { edits } => {
            let mut names: Vec<String> = edits.iter().map(|e| e.tensor.clone()).collect();
            names.sort();
            names.dedup();
            names
        }
        Proposal::LowRank { edit } => vec![edit.tensor.clone()],
    }
}

/// Check that a low-rank proposal matches the live tensor shape.
pub fn validate_proposal(model: &dyn CausalLm, proposal: &Proposal) -> Result<()> {
    match proposal {
        Proposal::Stop => Ok(()),
        Proposal::Sparse { edits } => {
            for e in edits {
                let (rows, cols) = model.tensor_shape(&e.tensor)?;
                if e.row >= rows || e.col >= cols {
                    return Err(KalwsError::msg("sparse edit index out of range"));
                }
            }
            Ok(())
        }
        Proposal::LowRank { edit } => {
            let (rows, cols) = model.tensor_shape(&edit.tensor)?;
            if edit.rank == 0 || edit.u.len() != rows * edit.rank || edit.v.len() != cols * edit.rank
            {
                return Err(KalwsError::msg("low-rank factor shape mismatch"));
            }
            Ok(())
        }
    }
}
