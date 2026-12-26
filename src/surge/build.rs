//! Build a patch directory from sparse edits or a low-rank update.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;

use super::lowrank::apply_lowrank;
use super::manifest::{DeltaFile, DeltaTensor, LoadedPatch, Manifest, ManifestTensor};
use super::proposal::{LowRankEdit, Rank1Edit};
use super::scalar::{read_scalar, write_scalar};
use crate::error::{KalwsError, Result};
use crate::hash::sha256_bytes;

/// Sparse patch directory from `(tensor, row, col, new_value)` edits.
pub fn make_sparse_dir(
    model_dir: &Path,
    base_model_sha256: String,
    edits: &[(String, usize, usize, f32)],
) -> Result<LoadedPatch> {
    let mut grouped: BTreeMap<String, Vec<(usize, usize, f32)>> = BTreeMap::new();
    for (name, row, col, value) in edits {
        grouped
            .entry(name.clone())
            .or_default()
            .push((*row, *col, *value));
    }
    let (st_bytes, _) = mmap_model(model_dir)?;
    let st = safetensors::SafeTensors::deserialize(&st_bytes)
        .map_err(|e| KalwsError::msg(format!("safetensors: {e}")))?;
    let mut tensors = Vec::new();
    let mut deltas = Vec::new();
    for (name, items) in grouped {
        let view = st
            .tensor(&name)
            .map_err(|e| KalwsError::msg(format!("{name}: {e}")))?;
        let mut target = tensor_f32(view.dtype(), view.data(), view.shape())?;
        let cols = view.shape()[1];
        for (row, col, value) in items {
            target[row * cols + col] = value;
        }
        let (manifest, delta) = diff_tensor(&name, "sparse", None, view, &target)?;
        tensors.push(manifest);
        deltas.push(delta);
    }
    Ok(pack(base_model_sha256, tensors, deltas))
}

/// Low-rank patch directory. Factors are stored, and changed indices are stored for bit-exact revert.
pub fn make_lowrank_dir(
    model_dir: &Path,
    base_model_sha256: String,
    edit: &LowRankEdit,
) -> Result<LoadedPatch> {
    let (st_bytes, _) = mmap_model(model_dir)?;
    let st = safetensors::SafeTensors::deserialize(&st_bytes)
        .map_err(|e| KalwsError::msg(format!("safetensors: {e}")))?;
    let view = st
        .tensor(&edit.tensor)
        .map_err(|e| KalwsError::msg(format!("{}: {e}", edit.tensor)))?;
    let shape = view.shape().to_vec();
    if shape.len() != 2 {
        return Err(KalwsError::msg("low-rank patch expects 2-D weights"));
    }
    let mut target = tensor_f32(view.dtype(), view.data(), &shape)?;
    apply_lowrank(
        &mut target,
        shape[0],
        shape[1],
        edit.rank,
        edit.scale,
        &edit.u,
        &edit.v,
    )?;
    let (mut manifest, mut delta) = diff_tensor(&edit.tensor, "lowrank", Some(edit.rank), view, &target)?;
    manifest.rank = Some(edit.rank);
    delta.rank = Some(edit.rank);
    delta.scale = Some(edit.scale);
    delta.u = edit.u.clone();
    delta.v = edit.v.clone();
    Ok(pack(base_model_sha256, vec![manifest], vec![delta]))
}

/// One or more rank-one edits. Same tensor may appear more than once; edits apply in order.
/// Factors are stored with scales baked into U so the matched random control can
/// reuse the low-rank path with the same rank and Frobenius norm.
pub fn make_rank1_dir(
    model_dir: &Path,
    base_model_sha256: String,
    edits: &[Rank1Edit],
) -> Result<LoadedPatch> {
    if edits.is_empty() {
        return Err(KalwsError::msg("rank1 patch needs at least one edit"));
    }
    let (st_bytes, _) = mmap_model(model_dir)?;
    let st = safetensors::SafeTensors::deserialize(&st_bytes)
        .map_err(|e| KalwsError::msg(format!("safetensors: {e}")))?;
    let mut by_tensor: BTreeMap<String, Vec<&Rank1Edit>> = BTreeMap::new();
    for edit in edits {
        by_tensor.entry(edit.tensor.clone()).or_default().push(edit);
    }
    let mut tensors = Vec::new();
    let mut deltas = Vec::new();
    for (name, group) in by_tensor {
        let view = st
            .tensor(&name)
            .map_err(|e| KalwsError::msg(format!("{name}: {e}")))?;
        let shape = view.shape().to_vec();
        if shape.len() != 2 {
            return Err(KalwsError::msg("rank1 patch expects 2-D weights"));
        }
        let rows = shape[0];
        let cols = shape[1];
        let mut target = tensor_f32(view.dtype(), view.data(), &shape)?;
        for edit in &group {
            apply_lowrank(&mut target, rows, cols, 1, edit.scale, &edit.u, &edit.v)?;
        }
        let rank = group.len();
        let mut u_mat = vec![0.0f32; rows * rank];
        let mut v_mat = vec![0.0f32; cols * rank];
        for (r, edit) in group.iter().enumerate() {
            for i in 0..rows {
                u_mat[i * rank + r] = edit.scale * edit.u.get(i).copied().unwrap_or(0.0);
            }
            for j in 0..cols {
                v_mat[j * rank + r] = edit.v.get(j).copied().unwrap_or(0.0);
            }
        }
        let (mut manifest, mut delta) = diff_tensor(&name, "rank1", Some(rank), view, &target)?;
        manifest.rank = Some(rank);
        delta.rank = Some(rank);
        delta.scale = Some(1.0);
        delta.u = u_mat;
        delta.v = v_mat;
        tensors.push(manifest);
        deltas.push(delta);
    }
    Ok(pack(base_model_sha256, tensors, deltas))
}

fn pack(base: String, tensors: Vec<ManifestTensor>, deltas: Vec<DeltaTensor>) -> LoadedPatch {
    LoadedPatch {
        manifest: Manifest {
            format: "kws-patch-2".into(),
            base_model_sha256: base,
            delta_sha256: String::new(),
            tensors,
        },
        delta: DeltaFile { tensors: deltas },
    }
}

fn mmap_model(model_dir: &Path) -> Result<(Vec<u8>, ())> {
    let file = File::open(model_dir.join("model.safetensors"))?;
    let mmap = unsafe { Mmap::map(&file)? };
    Ok((mmap.to_vec(), ()))
}

fn tensor_f32(dtype: safetensors::Dtype, data: &[u8], shape: &[usize]) -> Result<Vec<f32>> {
    let n: usize = shape.iter().product();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(read_scalar(dtype, data, i)?);
    }
    Ok(out)
}

fn diff_tensor(
    name: &str,
    form: &str,
    rank: Option<usize>,
    view: safetensors::tensor::TensorView<'_>,
    target: &[f32],
) -> Result<(ManifestTensor, DeltaTensor)> {
    let shape = view.shape().to_vec();
    let dtype = view.dtype();
    let mut raw = view.data().to_vec();
    let mut indices = Vec::new();
    let mut values = Vec::new();
    let mut original_values = Vec::new();
    let width = match dtype {
        safetensors::Dtype::F32 => 4,
        _ => 2,
    };
    for (i, new_v) in target.iter().enumerate() {
        let old = read_scalar(dtype, &raw, i)?;
        let before = raw[i * width..(i + 1) * width].to_vec();
        write_scalar(dtype, &mut raw, i, *new_v)?;
        if raw[i * width..(i + 1) * width] != before {
            indices.push(i as u32);
            values.push(*new_v);
            original_values.push(old);
        } else {
            // Rounding did not change the stored bits. Leave the original bytes.
            raw[i * width..(i + 1) * width].copy_from_slice(&before);
        }
    }
    let manifest = ManifestTensor {
        name: name.into(),
        form: form.into(),
        base_sha256: sha256_bytes(view.data()),
        edited_sha256: sha256_bytes(&raw),
        rank,
    };
    let delta = DeltaTensor {
        name: name.into(),
        form: form.into(),
        shape,
        dtype: format!("{dtype:?}").to_lowercase(),
        indices,
        values,
        original_values,
        rank,
        scale: None,
        u: Vec::new(),
        v: Vec::new(),
    };
    Ok((manifest, delta))
}
