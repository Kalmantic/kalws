//! Low-rank and sparse patch directories must round-trip bit-exactly.

use std::collections::HashMap;

use kalws::hash::sha256_file;
use kalws::surge::build::{make_lowrank_dir, make_sparse_dir};
use kalws::surge::edit::{apply_loaded, revert_loaded};
use kalws::surge::lowrank::apply_lowrank;
use kalws::surge::proposal::LowRankEdit;
use safetensors::tensor::{serialize_to_file, TensorView};
use safetensors::Dtype;

#[test]
fn lowrank_math_matches_outer_product() {
    let mut w = vec![1.0, 2.0, 3.0, 4.0];
    // W = W0 + (-1) * outer([1, 0], [0, 1]) => subtract 1 from W[0,1]
    apply_lowrank(&mut w, 2, 2, 1, -1.0, &[1.0, 0.0], &[0.0, 1.0]).unwrap();
    assert_eq!(w, vec![1.0, 1.0, 3.0, 4.0]);
}

#[test]
fn sparse_dir_apply_then_revert_is_bit_exact() {
    let dir = tempfile::tempdir().unwrap();
    write_f32(dir.path(), &[0.5, 1.0, 1.5, 2.0, 2.5, 3.0], 2, 3);
    let patch = make_sparse_dir(dir.path(), "unused".into(), &[("w".into(), 1, 2, 0.0)]).unwrap();
    let out = dir.path().join("patch");
    patch.write_dir(&out).unwrap();
    roundtrip_dir(dir.path(), &out);
}

#[test]
fn lowrank_dir_apply_then_revert_is_bit_exact() {
    let dir = tempfile::tempdir().unwrap();
    write_f32(dir.path(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3);
    let edit = LowRankEdit {
        tensor: "w".into(),
        rank: 1,
        scale: -0.25,
        u: vec![1.0, 0.5],
        v: vec![0.2, -0.1, 0.4],
    };
    let patch = make_lowrank_dir(dir.path(), "unused".into(), &edit).unwrap();
    assert_eq!(patch.delta.tensors[0].form, "lowrank");
    assert_eq!(patch.delta.tensors[0].rank, Some(1));
    assert!(!patch.delta.tensors[0].u.is_empty());
    let out = dir.path().join("patch");
    patch.write_dir(&out).unwrap();
    roundtrip_dir(dir.path(), &out);
}

#[test]
fn bf16_sparse_dir_keeps_header_and_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let bits: [u16; 2] = [0x3f80, 0xbf00];
    let bytes: Vec<u8> = bits.iter().flat_map(|v| v.to_le_bytes()).collect();
    let view = TensorView::new(Dtype::BF16, vec![1, 2], &bytes).unwrap();
    let mut map = HashMap::new();
    map.insert("w".to_string(), view);
    let mut meta = HashMap::new();
    meta.insert("format".to_string(), "pt".to_string());
    serialize_to_file(map, Some(meta), &dir.path().join("model.safetensors")).unwrap();
    let patch = make_sparse_dir(dir.path(), "unused".into(), &[("w".into(), 0, 1, 0.0)]).unwrap();
    let out = dir.path().join("patch");
    patch.write_dir(&out).unwrap();
    roundtrip_dir(dir.path(), &out);
}

fn write_f32(dir: &std::path::Path, data: &[f32], rows: usize, cols: usize) {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let view = TensorView::new(Dtype::F32, vec![rows, cols], &bytes).unwrap();
    let mut map = HashMap::new();
    map.insert("w".to_string(), view);
    serialize_to_file(map, None, &dir.join("model.safetensors")).unwrap();
}

fn roundtrip_dir(model_dir: &std::path::Path, patch_dir: &std::path::Path) {
    let original = std::fs::read(model_dir.join("model.safetensors")).unwrap();
    let patch = kalws::surge::manifest::LoadedPatch::read(patch_dir).unwrap();
    let patched = model_dir.join("patched.safetensors");
    apply_loaded(model_dir, &patch, &patched).unwrap();
    assert_ne!(
        sha256_file(&model_dir.join("model.safetensors")).unwrap(),
        sha256_file(&patched).unwrap()
    );
    assert_eq!(original.len(), std::fs::read(&patched).unwrap().len());

    let edited_dir = model_dir.join("edited");
    std::fs::create_dir_all(&edited_dir).unwrap();
    std::fs::copy(&patched, edited_dir.join("model.safetensors")).unwrap();
    let reverted = model_dir.join("reverted.safetensors");
    revert_loaded(&edited_dir, &patch, &reverted).unwrap();
    assert_eq!(original, std::fs::read(&reverted).unwrap());
}
