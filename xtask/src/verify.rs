//! Pre-push check: build, clippy, tests, then a fast real-model smoke run.

use std::path::PathBuf;
use std::process::Command;

use crate::smoke;

/// Run the full verification loop. Any failed step stops the process.
pub fn run() -> Result<(), String> {
    let root = repo_root()?;
    std::env::set_current_dir(&root).map_err(|e| e.to_string())?;

    // Build the CLI that the smoke test will call.
    run_cmd("cargo", &["build", "--release", "--offline"])?;
    // Clippy without --all-features: metal pulls objc2 and fails on Linux.
    run_cmd(
        "cargo",
        &[
            "clippy",
            "--offline",
            "--workspace",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ],
    )?;
    run_cmd("cargo", &["test", "--offline", "--workspace"])?;
    smoke::run(&root)?;
    println!("verify ok");
    Ok(())
}

fn repo_root() -> Result<PathBuf, String> {
    let mut dir = std::env::current_dir().map_err(|e| e.to_string())?;
    loop {
        if dir.join("Cargo.toml").exists() && dir.join("src/main.rs").exists() {
            return Ok(dir);
        }
        if !dir.pop() {
            return Err("could not find the kalws repo root".into());
        }
    }
}

fn run_cmd(bin: &str, args: &[&str]) -> Result<(), String> {
    println!("+ {bin} {}", args.join(" "));
    let status = Command::new(bin)
        .args(args)
        .status()
        .map_err(|e| format!("{bin}: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("{bin} {} failed", args.join(" ")))
    }
}
