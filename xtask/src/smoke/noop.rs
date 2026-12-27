//! Empty-patch check must return a no-op verdict.

use std::fs;
use std::path::Path;

use sha2::{Digest, Sha256};

use super::run_kalws;

pub fn check_empty_patch(root: &Path, bin: &Path, model: &Path, work: &Path) -> Result<(), String> {
    let patch = work.join("empty-patch");
    write_empty_patch(&patch)?;
    let out = work.join("check-noop.json");
    run_kalws(
        root,
        bin,
        &[
            "check",
            "--model",
            model.to_str().unwrap(),
            "--patch",
            patch.to_str().unwrap(),
            "--eval-text",
            "eval/smoke/neutral/pride_dev.txt",
            "--heldout-text",
            "eval/smoke/neutral/pride_heldout.txt",
            "--tasks",
            "tasks",
            "--max-tokens",
            "32",
            "--output",
            out.to_str().unwrap(),
        ],
    )?;
    let text = fs::read_to_string(&out).map_err(|e| e.to_string())?;
    if !text.contains("\"verdict\": \"noop\"") {
        return Err("empty patch check did not return noop".into());
    }
    Ok(())
}

fn write_empty_patch(dir: &Path) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let delta = "{\n  \"tensors\": []\n}\n";
    fs::write(dir.join("delta.json"), delta).map_err(|e| e.to_string())?;
    let mut hasher = Sha256::new();
    hasher.update(delta.as_bytes());
    let delta_sha = hex::encode(hasher.finalize());
    let manifest = format!(
        "{{\n  \"format\": \"kws-patch-2\",\n  \"base_model_sha256\": \"empty\",\n  \"delta_sha256\": \"{delta_sha}\",\n  \"tensors\": []\n}}\n"
    );
    fs::write(dir.join("manifest.json"), manifest).map_err(|e| e.to_string())?;
    Ok(())
}
