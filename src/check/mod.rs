//! `kalws check`: held-out eval, matched random control, accept or rollback.

mod control;
mod items;
mod report;

use std::path::{Path, PathBuf};

use crate::error::Result;
use crate::eval::{load_tokenizer, score_text_nlls};
use crate::hub::resolve_model;
use crate::model::qwen2::Qwen2Model;
use crate::model::select_device;
use crate::surge::edit::apply_loaded;
use crate::surge::manifest::LoadedPatch;
use crate::tasks::{load_task_dir, TaskItem};

pub use report::{CheckReport, Thresholds};

pub struct CheckArgs {
    pub model: String,
    pub patch: PathBuf,
    pub eval_text: Option<PathBuf>,
    pub heldout_text: Option<PathBuf>,
    pub tasks: PathBuf,
    pub max_tokens: usize,
    pub min_goal_delta: f64,
    pub max_guard_drop: f64,
    pub max_ppl_increase: f64,
    pub output: Option<PathBuf>,
    pub metal: bool,
}

pub fn run_check(args: CheckArgs) -> Result<()> {
    let dir = resolve_model(&args.model)?;
    let device = select_device(args.metal)?;
    let dev_text = read_or(&args.eval_text, "eval/pride_dev.txt")?;
    let held_text = read_or(&args.heldout_text, "eval/pride_heldout.txt")?;
    let all_items = load_task_dir(&args.tasks)?;
    let dev_items = filter_split(&all_items, "dev");
    let held_items = filter_split(&all_items, "heldout");
    let guard_items = filter_split(&all_items, "guard");
    let tokenizer = load_tokenizer(&dir)?;
    let patch = LoadedPatch::read(&args.patch)?;

    let mut base = Qwen2Model::load(&dir, device.clone())?;
    let baseline_dev =
        score_split(&mut base, &dir, &tokenizer, &dev_text, &dev_items, args.max_tokens)?;
    let baseline_held = score_split(
        &mut base,
        &dir,
        &tokenizer,
        &held_text,
        &held_items,
        args.max_tokens,
    )?;
    let guard_base = items::accuracy(&score_items(&mut base, &dir, &guard_items, args.max_tokens)?);

    let tmp = tempfile_dir()?;
    copy_sidecar(&dir, &tmp)?;
    apply_loaded(&dir, &patch, &tmp.join("model.safetensors"))?;
    let mut edited = Qwen2Model::load(&tmp, device.clone())?;
    let patched_dev = score_split(
        &mut edited,
        &dir,
        &tokenizer,
        &dev_text,
        &dev_items,
        args.max_tokens,
    )?;
    let patched_held = score_split(
        &mut edited,
        &dir,
        &tokenizer,
        &held_text,
        &held_items,
        args.max_tokens,
    )?;
    let guard_edit_results = score_items(&mut edited, &dir, &guard_items, args.max_tokens)?;
    let guard_patched = items::accuracy(&guard_edit_results);

    let (_, _, item_flips) = items::item_flips(
        &mut base,
        &mut edited,
        &dir,
        &held_items,
        args.max_tokens,
    )?;
    let (token_rescues, token_regressions) =
        items::token_flips(&mut base, &mut edited, &tokenizer, &held_text, args.max_tokens)?;

    control::apply_matched_random(&mut base, &patch, 99)?;
    let random_held = score_split(
        &mut base,
        &dir,
        &tokenizer,
        &held_text,
        &held_items,
        args.max_tokens,
    )?;

    let mut report = report::CheckReport {
        baseline_dev: baseline_dev.score,
        baseline_heldout: baseline_held.score,
        patched_dev: patched_dev.score,
        patched_heldout: patched_held.score,
        random_heldout: random_held.score,
        guard_baseline: guard_base,
        guard_patched,
        guard_ci: crate::stats::wilson_interval(
            guard_edit_results.iter().filter(|r| r.correct).count(),
            guard_edit_results.len(),
            1.96,
        ),
        item_flips,
        token_rescues,
        token_regressions,
        verdict: String::new(),
        reason: String::new(),
        thresholds: report::Thresholds {
            min_goal_delta: args.min_goal_delta,
            max_guard_drop: args.max_guard_drop,
            max_ppl_increase: args.max_ppl_increase,
        },
    };
    let (verdict, reason) = report::verdict(&report);
    report.verdict = verdict;
    report.reason = reason;
    report::print_summary(&report);
    let json = serde_json::to_string_pretty(&report)?;
    crate::out::line(&json);
    if let Some(path) = args.output {
        std::fs::write(path, json)?;
    }
    Ok(())
}

struct Scored {
    score: report::SplitScore,
}

fn score_split(
    model: &mut Qwen2Model,
    model_dir: &Path,
    tokenizer: &tokenizers::Tokenizer,
    text: &str,
    items: &[TaskItem],
    max_tokens: usize,
) -> Result<Scored> {
    let (ppl, nlls) = score_text_nlls(model, tokenizer, text, max_tokens)?;
    let results = score_items(model, model_dir, items, max_tokens)?;
    let correct = results.iter().filter(|r| r.correct).count();
    Ok(Scored {
        score: report::split_score(ppl, &nlls, correct, results.len()),
    })
}

fn score_items(
    model: &mut Qwen2Model,
    model_dir: &Path,
    items: &[TaskItem],
    max_tokens: usize,
) -> Result<Vec<crate::tasks::ItemResult>> {
    let mut out = Vec::new();
    for item in items {
        out.push(crate::tasks::score_item(model, model_dir, item, max_tokens)?);
    }
    Ok(out)
}

fn filter_split(items: &[TaskItem], split: &str) -> Vec<TaskItem> {
    items
        .iter()
        .filter(|i| i.split == split)
        .cloned()
        .collect()
}

fn read_or(path: &Option<PathBuf>, fallback: &str) -> Result<String> {
    if let Some(path) = path {
        return Ok(std::fs::read_to_string(path)?);
    }
    if Path::new(fallback).exists() {
        return Ok(std::fs::read_to_string(fallback)?);
    }
    Ok("The tower is 324 metres tall and stands in Paris.".into())
}

fn tempfile_dir() -> Result<PathBuf> {
    let dir = std::env::temp_dir().join(format!("kalws-check-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

fn copy_sidecar(from: &Path, to: &Path) -> Result<()> {
    for name in ["config.json", "tokenizer.json"] {
        std::fs::copy(from.join(name), to.join(name))?;
    }
    Ok(())
}
