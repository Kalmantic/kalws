//! Apply or revert a sparse patch by editing checkpoint bytes in place.
//!
//! The file header and Hugging Face metadata stay unchanged. That is what
//! makes revert restore the original checkpoint bit-exactly.

use std::path::Path;

use super::patch::KwsPatch;
use super::scalar::write_scalar;
use crate::error::{KalwsError, Result};
use crate::hash::sha256_bytes;

enum Direction {
    Apply,
    Revert,
}

/// Apply a sparse patch to a model folder and write a new safetensors file.
pub fn apply_patch(model_dir: &Path, patch: &KwsPatch, out_file: &Path) -> Result<()> {
    edit_file(model_dir, patch, out_file, Direction::Apply)
}

/// Revert a sparse patch. Restores original values and checks the base hash.
pub fn revert_patch(model_dir: &Path, patch: &KwsPatch, out_file: &Path) -> Result<()> {
    edit_file(model_dir, patch, out_file, Direction::Revert)
}

fn edit_file(model_dir: &Path, patch: &KwsPatch, out_file: &Path, dir: Direction) -> Result<()> {
    let path = model_dir.join("model.safetensors");
    // Copy the checkpoint bytes so the header, metadata, and tensor layout stay intact.
    let mut bytes = std::fs::read(&path)?;
    let planned = plan_edits(&bytes, patch, &dir)?;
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
    std::fs::write(out_file, bytes)?;
    Ok(())
}

/// One tensor edit planned against the current checkpoint bytes.
struct PlannedEdit {
    name: String,
    offset: usize,
    len: usize,
    dtype: safetensors::Dtype,
    indices: Vec<u32>,
    values: Vec<f32>,
    expect_after: String,
}

fn plan_edits(bytes: &[u8], patch: &KwsPatch, dir: &Direction) -> Result<Vec<PlannedEdit>> {
    let st = safetensors::SafeTensors::deserialize(bytes)
        .map_err(|e| KalwsError::msg(format!("safetensors: {e}")))?;
    let mut planned = Vec::new();
    for t in &patch.tensors {
        if t.form != "sparse" {
            return Err(KalwsError::msg(
                "only sparse patches are applied in phase 1; low-rank is a TODO",
            ));
        }
        let view = st
            .tensor(&t.name)
            .map_err(|e| KalwsError::msg(format!("patch tensor missing: {}: {e}", t.name)))?;
        let current_sha = sha256_bytes(view.data());
        let (expect_before, expect_after, values) = match dir {
            Direction::Apply => (
                t.base_sha256.as_str(),
                t.edited_sha256.clone(),
                t.values.clone(),
            ),
            Direction::Revert => (
                t.edited_sha256.as_str(),
                t.base_sha256.clone(),
                t.original_values.clone(),
            ),
        };
        if current_sha != expect_before {
            let what = match dir {
                Direction::Apply => "base sha256 mismatch",
                Direction::Revert => "edited sha256 mismatch; refuse to revert",
            };
            return Err(KalwsError::msg(format!("{}: {what}", t.name)));
        }
        planned.push(PlannedEdit {
            name: t.name.clone(),
            offset: data_offset(bytes, view.data())?,
            len: view.data().len(),
            dtype: view.dtype(),
            indices: t.indices.clone(),
            values,
            expect_after,
        });
    }
    Ok(planned)
}

/// Byte offset of a tensor payload inside the checkpoint file.
fn data_offset(file: &[u8], data: &[u8]) -> Result<usize> {
    let file_start = file.as_ptr() as usize;
    let data_start = data.as_ptr() as usize;
    let file_end = file_start + file.len();
    if data_start < file_start || data_start + data.len() > file_end {
        return Err(KalwsError::msg("tensor data is not inside the checkpoint"));
    }
    Ok(data_start - file_start)
}
