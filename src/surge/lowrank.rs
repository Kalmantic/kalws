//! Rank-r updates: W = W0 + scale * U V^T.

use crate::error::{KalwsError, Result};

/// Apply `scale * U V^T` to a row-major `[rows, cols]` matrix.
/// `u` is `[rows, rank]`, `v` is `[cols, rank]`.
pub fn apply_lowrank(
    weights: &mut [f32],
    rows: usize,
    cols: usize,
    rank: usize,
    scale: f32,
    u: &[f32],
    v: &[f32],
) -> Result<()> {
    if weights.len() != rows * cols {
        return Err(KalwsError::msg("low-rank weight length mismatch"));
    }
    if u.len() != rows * rank || v.len() != cols * rank {
        return Err(KalwsError::msg("low-rank factor shape mismatch"));
    }
    for i in 0..rows {
        for j in 0..cols {
            let mut dot = 0.0f32;
            for r in 0..rank {
                dot += u[i * rank + r] * v[j * rank + r];
            }
            weights[i * cols + j] += scale * dot;
        }
    }
    Ok(())
}

/// Frobenius norm of `scale * U V^T`, used to match a random control.
pub fn lowrank_norm(rows: usize, cols: usize, rank: usize, scale: f32, u: &[f32], v: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..rows {
        for j in 0..cols {
            let mut dot = 0.0f32;
            for r in 0..rank {
                dot += u[i * rank + r] * v[j * rank + r];
            }
            let d = scale * dot;
            sum += d * d;
        }
    }
    sum.sqrt()
}
