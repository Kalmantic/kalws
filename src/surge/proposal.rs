//! One editor proposal: a sparse delta or a rank-r update.

use serde::{Deserialize, Serialize};

/// Sparse write of one or more weights.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SparseEdit {
    pub tensor: String,
    pub row: usize,
    pub col: usize,
    pub value: f32,
}

/// Rank-r update: W = W0 + scale * U V^T.
/// U is `[rows, rank]`, V is `[cols, rank]`, both row-major.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LowRankEdit {
    pub tensor: String,
    pub rank: usize,
    pub scale: f32,
    pub u: Vec<f32>,
    pub v: Vec<f32>,
}

/// What the editor asked to try this iteration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum Proposal {
    #[serde(rename = "sparse")]
    Sparse { edits: Vec<SparseEdit> },
    #[serde(rename = "lowrank")]
    LowRank { edit: LowRankEdit },
    #[serde(rename = "stop")]
    Stop,
}
