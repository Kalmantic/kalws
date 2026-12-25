//! Sparse patch format, modeled on MIT CSAIL weight-space logs:
//! `edit.npz` + `manifest.json`, with sha256 per base tensor.
//!
//! We store the same fields as JSON so the tool stays pure Rust.
//! Sparse form: flat indices plus new values, and the original values for revert.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;
use serde::{Deserialize, Serialize};

use super::scalar::{read_scalar, write_scalar};
use crate::error::{KalwsError, Result};
use crate::hash::sha256_bytes;

/// One tensor edit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorPatch {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub form: String,
    pub base_sha256: String,
    pub edited_sha256: String,
    pub indices: Vec<u32>,
    /// New values in the tensor's native dtype, stored as f32 for JSON.
    /// Apply converts back to the original dtype bits.
    pub values: Vec<f32>,
    /// Original values, so revert is bit-exact even without the base file.
    pub original_values: Vec<f32>,
    /// Optional low-rank factors. Apply of low-rank is a TODO.
    #[serde(default)]
    pub rank: Option<usize>,
}

/// A full patch file (`*.kws-patch.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KwsPatch {
    pub format: String,
    pub base_model_sha256: String,
    pub tensors: Vec<TensorPatch>,
    pub note: String,
}

impl KwsPatch {
    pub fn read(path: &Path) -> Result<Self> {
        Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        std::fs::write(path, serde_json::to_string_pretty(self)?)?;
        Ok(())
    }
}

/// Build a sparse patch that writes `edits` into a copy of `model_dir`.
pub fn make_sparse_patch(
    model_dir: &Path,
    base_model_sha256: String,
    edits: &[(String, usize, usize, f32)],
) -> Result<KwsPatch> {
    let path = model_dir.join("model.safetensors");
    let file = File::open(&path)?;
    let mmap = unsafe { Mmap::map(&file)? };
    let st = safetensors::SafeTensors::deserialize(&mmap)
        .map_err(|e| KalwsError::msg(format!("safetensors: {e}")))?;

    let mut grouped: BTreeMap<String, Vec<(usize, usize, f32)>> = BTreeMap::new();
    for (name, row, col, value) in edits {
        grouped
            .entry(name.clone())
            .or_default()
            .push((*row, *col, *value));
    }

    let mut tensors = Vec::new();
    for (name, items) in grouped {
        let view = st
            .tensor(&name)
            .map_err(|e| KalwsError::msg(format!("{name}: {e}")))?;
        let shape = view.shape().to_vec();
        if shape.len() != 2 {
            return Err(KalwsError::msg("sparse patch expects 2-D weights"));
        }
        let cols = shape[1];
        let dtype = format!("{:?}", view.dtype()).to_lowercase();
        let base_sha = sha256_bytes(view.data());
        let mut raw = view.data().to_vec();
        let mut indices = Vec::new();
        let mut values = Vec::new();
        let mut original_values = Vec::new();
        for (row, col, new_v) in items {
            let flat = row * cols + col;
            let old = read_scalar(view.dtype(), &raw, flat)?;
            write_scalar(view.dtype(), &mut raw, flat, new_v)?;
            indices.push(flat as u32);
            values.push(new_v);
            original_values.push(old);
        }
        tensors.push(TensorPatch {
            name,
            shape,
            dtype,
            form: "sparse".into(),
            base_sha256: base_sha,
            edited_sha256: sha256_bytes(&raw),
            indices,
            values,
            original_values,
            rank: None,
        });
    }
    Ok(KwsPatch {
        format: "kws-patch-1".into(),
        base_model_sha256,
        tensors,
        note: "Sparse index/value patch. Low-rank form is reserved for later.".into(),
    })
}

// Re-export apply/revert so callers can keep using `patch::apply_patch`.
pub use super::edit::{apply_patch, revert_patch};
