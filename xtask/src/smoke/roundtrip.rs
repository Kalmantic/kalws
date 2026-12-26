//! Apply a patch, revert it, and require the original checkpoint hash.

use std::fs;
use std::path::Path;

use sha2::{Digest, Sha256};

use super::run_kalws;

pub fn bit_exact_roundtrip(
    root: &Path,
    bin: &Path,
    model: &Path,
    patch: &Path,
    work: &Path,
) -> Result<(), String> {
    let original = sha256_file(&model.join("model.safetensors"))?;
    let patched = work.join("patched.safetensors");
    run_kalws(
        root,
        bin,
        &[
            "surge",
            "--model",
            model.to_str().unwrap(),
            "--patch",
            patch.to_str().unwrap(),
            "--output",
            patched.to_str().unwrap(),
        ],
    )?;
    let patched_hash = sha256_file(&patched)?;
    if patched_hash == original {
        return Err("apply did not change the checkpoint hash".into());
    }

    let edited = work.join("edited-model");
    fs::create_dir_all(&edited).map_err(|e| e.to_string())?;
    fs::copy(&patched, edited.join("model.safetensors")).map_err(|e| e.to_string())?;
    let reverted = work.join("reverted.safetensors");
    run_kalws(
        root,
        bin,
        &[
            "surge",
            "--model",
            edited.to_str().unwrap(),
            "--patch",
            patch.to_str().unwrap(),
            "--revert",
            "--output",
            reverted.to_str().unwrap(),
        ],
    )?;
    let reverted_hash = sha256_file(&reverted)?;
    println!("original  {original}");
    println!("patched   {patched_hash}");
    println!("reverted  {reverted_hash}");
    if reverted_hash != original {
        return Err("revert was not bit-exact".into());
    }

    // Revert must also work when --model still points at the unpatched base.
    let from_base = work.join("reverted-from-base.safetensors");
    run_kalws(
        root,
        bin,
        &[
            "surge",
            "--model",
            model.to_str().unwrap(),
            "--patch",
            patch.to_str().unwrap(),
            "--revert",
            "--output",
            from_base.to_str().unwrap(),
        ],
    )?;
    let from_base_hash = sha256_file(&from_base)?;
    println!("from-base {from_base_hash}");
    if from_base_hash != original {
        return Err("revert from the base model was not bit-exact".into());
    }
    Ok(())
}

fn sha256_file(path: &Path) -> Result<String, String> {
    // Stream would be nicer, but a 1 GB checkpoint still fits in this VM.
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    Ok(hex::encode(hasher.finalize()))
}
