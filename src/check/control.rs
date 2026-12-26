//! Matched random-edit control: same sparsity, rank, and norm as the patch.

use rand::{Rng, SeedableRng};

use crate::error::Result;
use crate::model::CausalLm;
use crate::surge::lowrank::{apply_lowrank, lowrank_norm};
use crate::surge::manifest::LoadedPatch;

/// Apply a random edit with the same shape as `patch` to a live model.
pub fn apply_matched_random(model: &mut dyn CausalLm, patch: &LoadedPatch, seed: u64) -> Result<()> {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    for delta in &patch.delta.tensors {
        // rank1 stores factors the same way as lowrank (scales baked into U).
        if (delta.form == "lowrank" || delta.form == "rank1")
            && delta.rank.unwrap_or(0) > 0
            && !delta.u.is_empty()
        {
            apply_random_lowrank(model, delta, &mut rng)?;
        } else {
            apply_random_sparse(model, delta, &mut rng)?;
        }
    }
    Ok(())
}

fn apply_random_sparse(
    model: &mut dyn CausalLm,
    delta: &crate::surge::manifest::DeltaTensor,
    rng: &mut rand::rngs::StdRng,
) -> Result<()> {
    let (rows, cols) = model.tensor_shape(&delta.name)?;
    let n = delta.indices.len().max(1);
    let mut deltas: Vec<f32> = delta
        .values
        .iter()
        .zip(delta.original_values.iter())
        .map(|(new, old)| new - old)
        .collect();
    if deltas.is_empty() {
        deltas.push(0.0);
    }
    for i in 0..n {
        let row = rng.gen_range(0..rows);
        let col = rng.gen_range(0..cols);
        let old = model.get_weight(&delta.name, row, col)?;
        let step = deltas[i % deltas.len()];
        model.set_weight(&delta.name, row, col, old + step)?;
    }
    Ok(())
}

fn apply_random_lowrank(
    model: &mut dyn CausalLm,
    delta: &crate::surge::manifest::DeltaTensor,
    rng: &mut rand::rngs::StdRng,
) -> Result<()> {
    let (rows, cols) = model.tensor_shape(&delta.name)?;
    let rank = delta.rank.unwrap_or(1).max(1);
    let target = lowrank_norm(
        rows,
        cols,
        rank,
        delta.scale.unwrap_or(1.0),
        &delta.u,
        &delta.v,
    );
    let mut u: Vec<f32> = (0..rows * rank).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let mut v: Vec<f32> = (0..cols * rank).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let current = lowrank_norm(rows, cols, rank, 1.0, &u, &v).max(1e-8);
    let scale = if target == 0.0 { 0.0 } else { target / current };
    let mut data = model.tensor_f32(&delta.name)?;
    apply_lowrank(&mut data, rows, cols, rank, scale, &u, &v)?;
    let _ = (&mut u, &mut v);
    model.set_tensor_f32(&delta.name, &data)
}
