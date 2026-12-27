//! `kalws surge`: edit weights, or apply and revert a patch.

pub mod build;
mod compose;
pub mod cyber_grade;
pub mod edit;
mod edit_loop;
mod edit_step;
pub mod goal;
mod goal_load;
mod goal_nll;
pub mod guard;
mod live;
pub mod lowrank;
pub mod manifest;
pub mod memory;
mod mock;
pub mod parse;
pub mod patch;
pub mod proposal;
mod scalar;
pub mod shards;
pub mod tools;
pub mod vectors;

use std::path::PathBuf;

use crate::error::{KalwsError, Result};
use crate::hash::sha256_model_dir;
use crate::hub::resolve_model;

pub struct SurgeArgs {
    pub model: String,
    pub patch: Option<PathBuf>,
    pub output: Option<PathBuf>,
    pub revert: bool,
    pub make_zero_map: Option<PathBuf>,
    pub goal: Option<String>,
    pub map: Option<PathBuf>,
    pub skill_eval: Option<String>,
    pub editor_model: String,
    pub editor_provider: String,
    pub max_iters: usize,
    pub max_tokens: u64,
    pub max_usd: f64,
    pub protect_top: usize,
    pub mock_editor: bool,
    pub trace: Option<PathBuf>,
    pub max_eval_tokens: usize,
    pub max_dev_items: usize,
    /// Hide the scan map, PeakWeights tools, and list_protected from the editor.
    pub blind: bool,
    /// Grade proposals on CyberGym strict success (dev split only).
    pub cyber_grade: bool,
    pub cyber_split: Option<PathBuf>,
    pub proxy_prefilter: bool,
    pub metal: bool,
}

pub fn run_surge(args: SurgeArgs) -> Result<()> {
    let dir = resolve_model(&args.model)?;
    if let Some(goal) = args.goal.clone() {
        return edit_loop::run_loop(edit_loop::LoopArgs {
            model_dir: dir,
            goal,
            map: args.map,
            skill_eval: args.skill_eval,
            editor_model: args.editor_model,
            editor_provider: args.editor_provider,
            max_iters: args.max_iters,
            max_tokens: args.max_tokens,
            max_usd: args.max_usd,
            protect_top: args.protect_top,
            mock_editor: args.mock_editor,
            trace: args
                .trace
                .unwrap_or_else(|| PathBuf::from("surge-trace.jsonl")),
            output: args.output.unwrap_or_else(|| PathBuf::from("kalws-patch")),
            max_eval_tokens: args.max_eval_tokens,
            max_dev_items: args.max_dev_items,
            blind: args.blind,
            cyber_grade: args.cyber_grade,
            cyber_split: args.cyber_split,
            proxy_prefilter: args.proxy_prefilter,
            metal: args.metal,
        });
    }

    if let Some(map_path) = args.make_zero_map {
        return write_zero_patch(&dir, &map_path, args.output);
    }

    let patch_path = args
        .patch
        .ok_or_else(|| KalwsError::msg("surge needs --goal, --patch, or --from-map"))?;
    let patch = manifest::LoadedPatch::read(&patch_path)?;
    let out = args.output.unwrap_or_else(|| {
        if shards::is_sharded(&dir) {
            if args.revert {
                dir.join("reverted")
            } else {
                dir.join("patched")
            }
        } else if args.revert {
            dir.join("model.reverted.safetensors")
        } else {
            dir.join("model.patched.safetensors")
        }
    });
    if args.revert {
        edit::revert_loaded(&dir, &patch, &out)?;
        crate::out::line(format!("reverted patch -> {}", out.display()));
    } else {
        edit::apply_loaded(&dir, &patch, &out)?;
        crate::out::line(format!("applied patch -> {}", out.display()));
    }
    Ok(())
}

fn write_zero_patch(
    dir: &std::path::Path,
    map_path: &std::path::Path,
    output: Option<PathBuf>,
) -> Result<()> {
    let map = crate::scan::map::KwsMap::read(map_path)?;
    let source = if !map.skill_weights.is_empty() {
        map.skill_weights
            .iter()
            .map(|w| (w.tensor.clone(), w.row, w.col, 0.0))
            .collect::<Vec<_>>()
    } else {
        map.weights
            .iter()
            .map(|w| (w.tensor.clone(), w.row, w.col, 0.0))
            .collect()
    };
    let patch = build::make_sparse_dir(dir, sha256_model_dir(dir)?, &source)?;
    let out = output.unwrap_or_else(|| PathBuf::from("kalws-patch"));
    if out.extension().and_then(|s| s.to_str()) == Some("json") {
        patch::make_sparse_patch(dir, sha256_model_dir(dir)?, &source)?.write(&out)?;
    } else {
        patch.write_dir(&out)?;
    }
    crate::out::line(format!("wrote sparse zero-patch {}", out.display()));
    Ok(())
}
