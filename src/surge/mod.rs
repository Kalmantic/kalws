//! `kalws surge`: apply or revert a weight patch.
//!
//! The frontier-model editing loop is a TODO. Apply and revert of a sparse
//! patch are implemented and round-trip bit-exactly.

pub mod edit;
pub mod patch;
mod scalar;

use std::path::PathBuf;

use crate::error::Result;
use crate::hash::sha256_model_dir;
use crate::hub::resolve_model;

pub struct SurgeArgs {
    pub model: String,
    pub patch: Option<PathBuf>,
    pub output: Option<PathBuf>,
    pub revert: bool,
    pub make_zero_map: Option<PathBuf>,
}

pub fn run_surge(args: SurgeArgs) -> Result<()> {
    let dir = resolve_model(&args.model)?;
    if let Some(map_path) = args.make_zero_map {
        let map = crate::scan::map::KwsMap::read(&map_path)?;
        let edits: Vec<_> = map
            .weights
            .iter()
            .map(|w| (w.tensor.clone(), w.row, w.col, 0.0))
            .collect();
        let patch = patch::make_sparse_patch(&dir, sha256_model_dir(&dir)?, &edits)?;
        let out = args
            .output
            .unwrap_or_else(|| PathBuf::from("zero.kws-patch.json"));
        patch.write(&out)?;
        println!("wrote sparse zero-patch {}", out.display());
        return Ok(());
    }

    let patch_path = args
        .patch
        .ok_or_else(|| crate::error::KalwsError::msg("surge needs --patch or --from-map"))?;
    let patch = patch::KwsPatch::read(&patch_path)?;
    let out = args.output.unwrap_or_else(|| {
        if args.revert {
            dir.join("model.reverted.safetensors")
        } else {
            dir.join("model.patched.safetensors")
        }
    });
    if args.revert {
        patch::revert_patch(&dir, &patch, &out)?;
        println!("reverted patch -> {}", out.display());
    } else {
        patch::apply_patch(&dir, &patch, &out)?;
        println!("applied patch -> {}", out.display());
    }
    println!("TODO: frontier-model editing loop is not implemented yet.");
    Ok(())
}
