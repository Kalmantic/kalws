//! Rank-one patches round-trip bit-exactly and match random-control rank/norm.

use std::collections::HashMap;

use kalws::hash::sha256_file;
use kalws::surge::build::make_rank1_dir;
use kalws::surge::edit::{apply_loaded, revert_loaded};
use kalws::surge::lowrank::lowrank_norm;
use kalws::surge::proposal::Rank1Edit;
use safetensors::tensor::{serialize_to_file, TensorView};
use safetensors::Dtype;

#[test]
fn rank1_dir_apply_then_revert_is_bit_exact() {
    let dir = tempfile::tempdir().unwrap();
    write_f32(dir.path(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3);
    let edit = Rank1Edit {
        tensor: "w".into(),
        scale: -0.25,
        u: vec![1.0, 0.5],
        v: vec![0.2, -0.1, 0.4],
    };
    let patch = make_rank1_dir(dir.path(), "unused".into(), &[edit]).unwrap();
    assert_eq!(patch.delta.tensors[0].form, "rank1");
    assert_eq!(patch.delta.tensors[0].rank, Some(1));
    assert!(!patch.delta.tensors[0].u.is_empty());
    assert!(!patch.delta.tensors[0].indices.is_empty());
    let out = dir.path().join("patch");
    patch.write_dir(&out).unwrap();
    roundtrip_dir(dir.path(), &out);
}

#[test]
fn multi_rank1_stores_rank_equal_to_edit_count() {
    let dir = tempfile::tempdir().unwrap();
    write_f32(dir.path(), &[1.0, 0.0, 0.0, 1.0], 2, 2);
    let edits = vec![
        Rank1Edit {
            tensor: "w".into(),
            scale: 0.1,
            u: vec![1.0, 0.0],
            v: vec![1.0, 0.0],
        },
        Rank1Edit {
            tensor: "w".into(),
            scale: -0.05,
            u: vec![0.0, 1.0],
            v: vec![0.0, 1.0],
        },
    ];
    let patch = make_rank1_dir(dir.path(), "unused".into(), &edits).unwrap();
    let delta = &patch.delta.tensors[0];
    assert_eq!(delta.form, "rank1");
    assert_eq!(delta.rank, Some(2));
    // Scales are baked into U; stored scale is 1.0 for the random-control path.
    assert_eq!(delta.scale, Some(1.0));
    let norm = lowrank_norm(2, 2, 2, delta.scale.unwrap(), &delta.u, &delta.v);
    assert!(norm > 0.0);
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
    let edited_dir = model_dir.join("edited");
    std::fs::create_dir_all(&edited_dir).unwrap();
    std::fs::copy(&patched, edited_dir.join("model.safetensors")).unwrap();
    let reverted = model_dir.join("reverted.safetensors");
    revert_loaded(&edited_dir, &patch, &reverted).unwrap();
    assert_eq!(original, std::fs::read(&reverted).unwrap());
}
