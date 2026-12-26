//! Sparse patch apply/revert must restore the original bytes.

use std::collections::HashMap;

use kalws::hash::sha256_file;
use kalws::surge::patch::{apply_patch, make_sparse_patch, revert_patch};
use safetensors::tensor::{serialize_to_file, TensorView};
use safetensors::Dtype;

#[test]
fn sparse_apply_then_revert_is_bit_exact() {
    let dir = tempfile::tempdir().unwrap();
    let model_dir = dir.path();
    // Tiny f32 matrix so the test does not need a real LLM.
    let data: Vec<f32> = (0..12).map(|i| i as f32 * 0.5).collect();
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let view = TensorView::new(Dtype::F32, vec![3, 4], &bytes).unwrap();
    let mut map = HashMap::new();
    map.insert("w".to_string(), view);
    serialize_to_file(map, None, &model_dir.join("model.safetensors")).unwrap();

    roundtrip(model_dir, "w", 1, 2);
}

#[test]
fn bf16_apply_then_revert_keeps_header_and_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let model_dir = dir.path();
    // Two BF16 values: 1.0 and -0.5, stored as little-endian bits.
    let bits: [u16; 2] = [0x3f80, 0xbf00];
    let bytes: Vec<u8> = bits.iter().flat_map(|v| v.to_le_bytes()).collect();
    let view = TensorView::new(Dtype::BF16, vec![1, 2], &bytes).unwrap();
    let mut map = HashMap::new();
    map.insert("w".to_string(), view);
    let mut meta = HashMap::new();
    meta.insert("format".to_string(), "pt".to_string());
    serialize_to_file(map, Some(meta), &model_dir.join("model.safetensors")).unwrap();

    roundtrip(model_dir, "w", 0, 1);
}

fn roundtrip(model_dir: &std::path::Path, tensor: &str, row: usize, col: usize) {
    let original = std::fs::read(model_dir.join("model.safetensors")).unwrap();
    let patch = make_sparse_patch(
        model_dir,
        "unused".into(),
        &[(tensor.into(), row, col, 0.0)],
    )
    .unwrap();

    let patched = model_dir.join("patched.safetensors");
    apply_patch(model_dir, &patch, &patched).unwrap();
    assert_ne!(
        sha256_file(&model_dir.join("model.safetensors")).unwrap(),
        sha256_file(&patched).unwrap()
    );
    // Apply must keep the file length, including any metadata header.
    assert_eq!(
        original.len(),
        std::fs::read(&patched).unwrap().len(),
        "apply must not rewrite the safetensors header"
    );

    // Revert from the patched file restores the original bytes.
    let edited_dir = model_dir.join("edited");
    std::fs::create_dir_all(&edited_dir).unwrap();
    std::fs::copy(&patched, edited_dir.join("model.safetensors")).unwrap();
    let reverted = model_dir.join("reverted.safetensors");
    revert_patch(&edited_dir, &patch, &reverted).unwrap();

    let restored = std::fs::read(&reverted).unwrap();
    assert_eq!(original, restored, "revert must restore the original bytes");

    // Revert from the unpatched base model is also valid: the output is the base.
    let from_base = model_dir.join("reverted-from-base.safetensors");
    revert_patch(model_dir, &patch, &from_base).unwrap();
    assert_eq!(
        original,
        std::fs::read(&from_base).unwrap(),
        "revert from the base model must keep the original bytes"
    );
}
