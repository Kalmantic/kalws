//! Fast end-to-end smoke: scan, mock surge, check, revert, MCP.

mod cyber;
mod mcp;
mod noop;
mod roundtrip;

use std::fs;
use std::path::{Path, PathBuf};

/// Run the smoke path on Qwen2.5-0.5B and check a bit-exact revert.
pub fn run(root: &Path) -> Result<(), String> {
    let bin = root.join("target/release/kalws");
    if !bin.exists() {
        return Err(format!("missing {}", bin.display()));
    }
    // CyberGym mock path never needs a checkpoint.
    cyber::run(root, &bin)?;
    let model = match find_model() {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("smoke: skipping Qwen2.5 path ({msg})");
            println!("smoke ok");
            return Ok(());
        }
    };
    let work = std::env::temp_dir().join("kalws-verify");
    let _ = fs::remove_dir_all(&work);
    fs::create_dir_all(&work).map_err(|e| e.to_string())?;

    let map = work.join("smoke.kws-map.json");
    // Keep the smoke short: no knockout sweep, tiny token budget.
    run_kalws(
        root,
        &bin,
        &[
            "scan",
            "--model",
            model.to_str().unwrap(),
            "--top-k",
            "4",
            "--skill",
            "math",
            "--knockout",
            "false",
            "--agent",
            "--editor-provider",
            "kalvin",
            "--dry-run",
            "--max-tokens",
            "32",
            "--output",
            map.to_str().unwrap(),
        ],
    )?;
    let map_text = fs::read_to_string(&map).map_err(|e| e.to_string())?;
    if !map_text.contains("\"kws-map-2\"") {
        return Err("scan map is not kws-map-2".into());
    }

    let patch = work.join("surge-patch");
    let trace = work.join("surge-trace.jsonl");
    run_kalws(
        root,
        &bin,
        &[
            "surge",
            "--model",
            model.to_str().unwrap(),
            "--goal",
            "raise math accuracy",
            "--skill-eval",
            "math",
            "--map",
            map.to_str().unwrap(),
            "--protect-top",
            "2",
            "--mock-editor",
            "--editor-provider",
            "kalvin",
            "--max-iters",
            "2",
            "--max-eval-tokens",
            "32",
            "--max-dev-items",
            "8",
            "--output",
            patch.to_str().unwrap(),
            "--trace",
            trace.to_str().unwrap(),
        ],
    )?;
    if !trace.exists() {
        return Err("surge did not write a trace".into());
    }

    // An empty patch must check as a no-op, not as accept.
    noop::check_empty_patch(root, &bin, &model, &work)?;

    // If the mock loop accepted nothing, still exercise apply/revert with a zero patch.
    let hash_patch = if patch_has_tensors(&patch)? {
        patch.clone()
    } else {
        let zero = work.join("zero-patch");
        run_kalws(
            root,
            &bin,
            &[
                "surge",
                "--model",
                model.to_str().unwrap(),
                "--from-map",
                map.to_str().unwrap(),
                "--output",
                zero.to_str().unwrap(),
            ],
        )?;
        zero
    };

    let check_out = work.join("check.json");
    run_kalws(
        root,
        &bin,
        &[
            "check",
            "--model",
            model.to_str().unwrap(),
            "--patch",
            hash_patch.to_str().unwrap(),
            "--eval-text",
            "eval/smoke/neutral/pride_dev.txt",
            "--heldout-text",
            "eval/smoke/neutral/pride_heldout.txt",
            "--tasks",
            "tasks",
            "--max-tokens",
            "32",
            "--output",
            check_out.to_str().unwrap(),
        ],
    )?;
    let check_text = fs::read_to_string(&check_out).map_err(|e| e.to_string())?;
    if !check_text.contains("\"verdict\"") {
        return Err("check report has no verdict".into());
    }

    roundtrip::bit_exact_roundtrip(root, &bin, &model, &hash_patch, &work)?;
    mcp::mcp_smoke(root, &bin)?;
    println!("smoke ok");
    Ok(())
}

fn find_model() -> Result<PathBuf, String> {
    if let Ok(path) = std::env::var("KALWS_MODEL") {
        let p = PathBuf::from(path);
        if p.join("model.safetensors").exists() {
            return Ok(p);
        }
    }
    let fallback = PathBuf::from("/agent/models/Qwen2.5-0.5B");
    if fallback.join("model.safetensors").exists() {
        return Ok(fallback);
    }
    Err("set KALWS_MODEL to a local Qwen2.5-0.5B folder".into())
}

fn patch_has_tensors(patch: &Path) -> Result<bool, String> {
    let text = fs::read_to_string(patch.join("manifest.json")).map_err(|e| e.to_string())?;
    Ok(text.contains("\"name\""))
}

pub fn run_kalws(root: &Path, bin: &Path, args: &[&str]) -> Result<(), String> {
    println!("+ kalws {}", args.join(" "));
    let status = std::process::Command::new(bin)
        .args(args)
        .current_dir(root)
        .status()
        .map_err(|e| e.to_string())?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("kalws {} failed", args.join(" ")))
    }
}
