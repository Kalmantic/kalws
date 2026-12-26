//! Patch directory: `manifest.json` plus `delta.json`.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{KalwsError, Result};
use crate::hash::sha256_file;

/// One tensor entry in the manifest.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManifestTensor {
    pub name: String,
    pub form: String,
    pub base_sha256: String,
    pub edited_sha256: String,
    pub rank: Option<usize>,
}

/// Patch manifest tied to the base model hash.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub format: String,
    pub base_model_sha256: String,
    pub delta_sha256: String,
    pub tensors: Vec<ManifestTensor>,
}

/// Sparse or low-rank payload for one tensor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeltaTensor {
    pub name: String,
    pub form: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    #[serde(default)]
    pub indices: Vec<u32>,
    #[serde(default)]
    pub values: Vec<f32>,
    #[serde(default)]
    pub original_values: Vec<f32>,
    #[serde(default)]
    pub rank: Option<usize>,
    #[serde(default)]
    pub scale: Option<f32>,
    #[serde(default)]
    pub u: Vec<f32>,
    #[serde(default)]
    pub v: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeltaFile {
    pub tensors: Vec<DeltaTensor>,
}

/// A loaded patch directory or a legacy single JSON file.
#[derive(Debug, Clone)]
pub struct LoadedPatch {
    pub manifest: Manifest,
    pub delta: DeltaFile,
}

impl LoadedPatch {
    pub fn read(path: &Path) -> Result<Self> {
        if path.is_dir() {
            return read_dir(path);
        }
        let legacy: super::patch::KwsPatch = super::patch::KwsPatch::read(path)?;
        Ok(Self::from_legacy(&legacy))
    }

    pub fn from_legacy(legacy: &super::patch::KwsPatch) -> Self {
        legacy_to_loaded(legacy)
    }

    pub fn write_dir(&self, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        let delta_path = dir.join("delta.json");
        let delta_text = serde_json::to_string_pretty(&self.delta)?;
        std::fs::write(&delta_path, &delta_text)?;
        let mut manifest = self.manifest.clone();
        manifest.delta_sha256 = sha256_file(&delta_path)?;
        std::fs::write(
            dir.join("manifest.json"),
            serde_json::to_string_pretty(&manifest)?,
        )?;
        Ok(())
    }

    /// Number of stored sparse indices across tensors.
    pub fn sparsity(&self) -> usize {
        self.delta.tensors.iter().map(|t| t.indices.len()).sum()
    }

    /// True when the patch would not change any weight.
    pub fn is_noop(&self) -> bool {
        self.delta.tensors.iter().all(|t| t.indices.is_empty())
    }
}

fn read_dir(dir: &Path) -> Result<LoadedPatch> {
    let manifest: Manifest =
        serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json"))?)?;
    let delta_path = dir.join("delta.json");
    let delta_sha = sha256_file(&delta_path)?;
    if delta_sha != manifest.delta_sha256 {
        return Err(KalwsError::msg("delta.json sha256 mismatch"));
    }
    let delta: DeltaFile = serde_json::from_str(&std::fs::read_to_string(delta_path)?)?;
    Ok(LoadedPatch { manifest, delta })
}

fn legacy_to_loaded(legacy: &super::patch::KwsPatch) -> LoadedPatch {
    let mut tensors = Vec::new();
    let mut deltas = Vec::new();
    for t in &legacy.tensors {
        tensors.push(ManifestTensor {
            name: t.name.clone(),
            form: t.form.clone(),
            base_sha256: t.base_sha256.clone(),
            edited_sha256: t.edited_sha256.clone(),
            rank: t.rank,
        });
        deltas.push(DeltaTensor {
            name: t.name.clone(),
            form: t.form.clone(),
            shape: t.shape.clone(),
            dtype: t.dtype.clone(),
            indices: t.indices.clone(),
            values: t.values.clone(),
            original_values: t.original_values.clone(),
            rank: t.rank,
            scale: None,
            u: Vec::new(),
            v: Vec::new(),
        });
    }
    LoadedPatch {
        manifest: Manifest {
            format: legacy.format.clone(),
            base_model_sha256: legacy.base_model_sha256.clone(),
            delta_sha256: String::new(),
            tensors,
        },
        delta: DeltaFile { tensors: deltas },
    }
}

pub fn patch_output_dir(path: Option<PathBuf>) -> PathBuf {
    path.unwrap_or_else(|| PathBuf::from("kalws-patch"))
}
