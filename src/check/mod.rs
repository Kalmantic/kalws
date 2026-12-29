//! `kalws check`: held-out eval, matched random control, accept or rollback.

mod control;
mod fs;
mod items;
mod report;

use std::path::{Path, PathBuf};

use crate::error::Result;
use crate::eval::{load_tokenizer, score_text_nlls};
use crate::hub::resolve_model;
use crate::model::select_device;
use crate::model::{load_causal_lm, CausalLm};
use crate::surge::edit::apply_loaded;
use crate::surge::manifest::LoadedPatch;
use crate::tasks::{load_task_dir, TaskItem};

use fs::{copy_sidecar, filter_split, read_or, tempfile_dir};

pub use report::{noop_verdict as report_noop_verdict, CheckReport, Thresholds};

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
    let dev_text = read_or(&args.eval_text, "eval/smoke/neutral/pride_dev.txt")?;
    let held_text = read_or(&args.heldout_text, "eval/smoke/neutral/pride_heldout.txt")?;
    let all_items = load_task_dir(&args.tasks)?;
    let dev_items = filter_split(&all_items, "dev");
    let held_items = filter_split(&all_items, "heldout");
    let guard_items = filter_split(&all_items, "guard");
    let tokenizer = load_tokenizer(&dir)?;
    let patch = LoadedPatch::read(&args.patch)?;

    let mut base = load_causal_lm(&dir, device.clone())?;
    let baseline_dev = score_split(
        &mut base,
        &dir,
        &tokenizer,
        &dev_text,
        &dev_items,
        args.max_tokens,
    )?;
    let baseline_held = score_split(
        &mut base,
        &dir,
        &tokenizer,
        &held_text,
        &held_items,
        args.max_tokens,
    )?;
    let guard_base = items::accuracy(&score_items(
        &mut base,
        &dir,
        &guard_items,
        args.max_tokens,
    )?);

    let tmp = tempfile_dir()?;
    copy_sidecar(&dir, &tmp)?;
    let patched_out = if crate::surge::shards::is_sharded(&dir) {
        tmp.clone()
    } else {
        tmp.join("model.safetensors")
    };
    apply_loaded(&dir, &patch, &patched_out)?;
    let mut edited = load_causal_lm(&tmp, device.clone())?;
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

    let (_, _, item_flips) =
        items::item_flips(&mut base, &mut edited, &dir, &held_items, args.max_tokens)?;
    let (token_rescues, token_regressions) = items::token_flips(
        &mut base,
        &mut edited,
        &tokenizer,
        &held_text,
        args.max_tokens,
    )?;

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
    let (verdict, reason) = if patch.is_noop() {
        // An empty patch leaves every metric unchanged. That is not an accept.
        report::noop_verdict()
    } else {
        report::verdict(&report)
    };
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
    model: &mut dyn CausalLm,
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
    model: &mut dyn CausalLm,
    model_dir: &Path,
    items: &[TaskItem],
    max_tokens: usize,
) -> Result<Vec<crate::tasks::ItemResult>> {
    let mut out = Vec::new();
    for item in items {
        out.push(crate::tasks::score_item(
            model, model_dir, item, max_tokens,
        )?);
    }
    Ok(out)
}

