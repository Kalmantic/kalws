//! One editor proposal: sparse, low-rank, or rank-one via vector ids.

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

/// One rank-one edit. `u` has `rows` entries, `v` has `cols` entries.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Rank1Edit {
    pub tensor: String,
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
    /// One or more rank-one updates. Applied in order on the live model.
    #[serde(rename = "rank1")]
    Rank1 { edits: Vec<Rank1Edit> },
    #[serde(rename = "stop")]
    Stop,
}
