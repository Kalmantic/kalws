//! Apply or revert a patch by editing checkpoint bytes in place.
//!
//! The file header and Hugging Face metadata stay unchanged. That is what
//! makes revert restore the original checkpoint bit-exactly.

use std::path::Path;

use super::manifest::LoadedPatch;
use super::patch::KwsPatch;
use super::scalar::write_scalar;
use crate::error::{KalwsError, Result};
use crate::hash::sha256_bytes;

enum Direction {
    Apply,
    Revert,
}

/// Apply a legacy single-file sparse patch.
pub fn apply_patch(model_dir: &Path, patch: &KwsPatch, out_file: &Path) -> Result<()> {
    apply_loaded(model_dir, &LoadedPatch::from_legacy(patch), out_file)
}

/// Revert a legacy single-file sparse patch.
pub fn revert_patch(model_dir: &Path, patch: &KwsPatch, out_file: &Path) -> Result<()> {
    revert_loaded(model_dir, &LoadedPatch::from_legacy(patch), out_file)
}

/// Apply a patch directory or a loaded patch.
pub fn apply_loaded(model_dir: &Path, patch: &LoadedPatch, out_file: &Path) -> Result<()> {
    edit_file(model_dir, patch, out_file, Direction::Apply)
}

/// Revert a patch directory or a loaded patch.
pub fn revert_loaded(model_dir: &Path, patch: &LoadedPatch, out_file: &Path) -> Result<()> {
    edit_file(model_dir, patch, out_file, Direction::Revert)
}

fn edit_file(model_dir: &Path, patch: &LoadedPatch, out_file: &Path, dir: Direction) -> Result<()> {
    if super::shards::is_sharded(model_dir) {
        return edit_sharded(model_dir, patch, out_file, dir);
    }
    let path = model_dir.join("model.safetensors");
    // Copy the checkpoint bytes so the header, metadata, and tensor layout stay intact.
    let mut bytes = std::fs::read(&path)?;
    apply_planned(&mut bytes, patch, &dir, false)?;
    std::fs::write(out_file, bytes)?;
    Ok(())
}

fn edit_sharded(model_dir: &Path, patch: &LoadedPatch, out: &Path, dir: Direction) -> Result<()> {
    // Sharded HF checkpoints keep original shard names so revert stays bit-exact.
    let dest_dir = if out.extension().and_then(|s| s.to_str()) == Some("safetensors") {
        return Err(KalwsError::msg(
            "sharded checkpoints need --output as a directory, not a .safetensors file",
        ));
    } else {
        out
    };
    super::shards::copy_shards(model_dir, dest_dir)?;
    for path in crate::hub::safetensors_paths(dest_dir)? {
        let mut bytes = std::fs::read(&path)?;
        apply_planned(&mut bytes, patch, &dir, true)?;
        std::fs::write(&path, bytes)?;
    }
    Ok(())
}

fn apply_planned(
    bytes: &mut [u8],
    patch: &LoadedPatch,
    dir: &Direction,
    skip_missing: bool,
) -> Result<()> {
    let planned = plan_edits(bytes, patch, dir, skip_missing)?;
    for edit in planned {
        if edit.indices.len() != edit.values.len() {
            return Err(KalwsError::msg(format!(
                "{}: patch index/value length mismatch",
                edit.name
            )));
        }
        for (i, idx) in edit.indices.iter().enumerate() {
            write_scalar(
                edit.dtype,
                &mut bytes[edit.offset..],
                *idx as usize,
                edit.values[i],
            )?;
        }
        let after = sha256_bytes(&bytes[edit.offset..edit.offset + edit.len]);
        if after != edit.expect_after {
            return Err(KalwsError::msg(format!(
                "{}: tensor sha256 mismatch after edit",
                edit.name
            )));
        }
    }
    Ok(())
}

struct PlannedEdit {
    name: String,
    offset: usize,
    len: usize,
    dtype: safetensors::Dtype,
    indices: Vec<u32>,
    values: Vec<f32>,
    expect_after: String,
}

fn plan_edits(
    bytes: &[u8],
    patch: &LoadedPatch,
    dir: &Direction,
    skip_missing: bool,
) -> Result<Vec<PlannedEdit>> {
    let st = safetensors::SafeTensors::deserialize(bytes)
        .map_err(|e| KalwsError::msg(format!("safetensors: {e}")))?;
    let mut planned = Vec::new();
    for (meta, delta) in patch
        .manifest
        .tensors
        .iter()
        .zip(patch.delta.tensors.iter())
    {
        if delta.form != "sparse" && delta.form != "lowrank" && delta.form != "rank1" {
            return Err(KalwsError::msg(format!(
                "{}: unknown patch form {}",
                delta.name, delta.form
            )));
        }
        if delta.indices.is_empty() && (delta.form == "lowrank" || delta.form == "rank1") {
            return Err(KalwsError::msg(
                "low-rank/rank1 patch is missing stored changed indices",
            ));
        }
        let view = match st.tensor(&delta.name) {
            Ok(view) => view,
            Err(e) if skip_missing => {
                let _ = e;
                continue;
            }
            Err(e) => {
                return Err(KalwsError::msg(format!(
                    "patch tensor missing: {}: {e}",
                    delta.name
                )));
            }
        };
        let current_sha = sha256_bytes(view.data());
        // Revert from the unpatched base is a no-op for this tensor.
        if matches!(dir, Direction::Revert) && current_sha == meta.base_sha256 {
            continue;
        }
        let (expect_before, expect_after, values) = match dir {
            Direction::Apply => (
                meta.base_sha256.as_str(),
                meta.edited_sha256.clone(),
                delta.values.clone(),
            ),
            Direction::Revert => (
                meta.edited_sha256.as_str(),
                meta.base_sha256.clone(),
                delta.original_values.clone(),
            ),
        };
        if current_sha != expect_before {
            let what = match dir {
                Direction::Apply => "base sha256 mismatch",
                Direction::Revert => {
                    "checkpoint is neither the patched tensor nor the base tensor; refuse to revert"
                }
            };
            return Err(KalwsError::msg(format!("{}: {what}", delta.name)));
        }
        planned.push(PlannedEdit {
            name: delta.name.clone(),
            offset: data_offset(bytes, view.data())?,
            len: view.data().len(),
            dtype: view.dtype(),
            indices: delta.indices.clone(),
            values,
            expect_after,
        });
    }
    Ok(planned)
}

fn data_offset(file: &[u8], data: &[u8]) -> Result<usize> {
    let file_start = file.as_ptr() as usize;
    let data_start = data.as_ptr() as usize;
    let file_end = file_start + file.len();
    if data_start < file_start || data_start + data.len() > file_end {
        return Err(KalwsError::msg("tensor data is not inside the checkpoint"));
    }
    Ok(data_start - file_start)
}
