//! Legacy single-file sparse patch (`kws-patch-1`).
//! New runs write a directory with `manifest.json` and `delta.json`.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::Result;

/// One tensor edit in the legacy file format.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorPatch {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub form: String,
    pub base_sha256: String,
    pub edited_sha256: String,
    pub indices: Vec<u32>,
    pub values: Vec<f32>,
    pub original_values: Vec<f32>,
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

/// Build a legacy sparse patch. Prefer `build::make_sparse_dir` for new runs.
pub fn make_sparse_patch(
    model_dir: &Path,
    base_model_sha256: String,
    edits: &[(String, usize, usize, f32)],
) -> Result<KwsPatch> {
    let loaded = super::build::make_sparse_dir(model_dir, base_model_sha256, edits)?;
    Ok(loaded_to_legacy(loaded))
}

fn loaded_to_legacy(loaded: super::manifest::LoadedPatch) -> KwsPatch {
    let mut tensors = Vec::new();
    for (meta, delta) in loaded
        .manifest
        .tensors
        .into_iter()
        .zip(loaded.delta.tensors)
    {
        tensors.push(TensorPatch {
            name: delta.name,
            shape: delta.shape,
            dtype: delta.dtype,
            form: delta.form,
            base_sha256: meta.base_sha256,
            edited_sha256: meta.edited_sha256,
            indices: delta.indices,
            values: delta.values,
            original_values: delta.original_values,
            rank: delta.rank,
        });
    }
    KwsPatch {
        format: "kws-patch-1".into(),
        base_model_sha256: loaded.manifest.base_model_sha256,
        tensors,
        note: "Sparse index/value patch with original values for bit-exact revert.".into(),
    }
}

pub use super::edit::{apply_loaded, apply_patch, revert_loaded, revert_patch};
