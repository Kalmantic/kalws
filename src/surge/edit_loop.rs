//! Frontier-model editing loop: propose, apply, eval, accept or rollback.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;

use serde_json::json;

use super::compose::compose_patch;
use super::edit_step::{next_proposal, try_proposal, NextIn};
use super::goal::{score_goal, GoalSpec};
use super::guard::load_protect;
use super::proposal::Proposal;
use super::vectors::VectorStore;
use crate::editor::provider_from_name;
use crate::error::Result;
use crate::hash::sha256_model_dir;
use crate::model::select_device;
use crate::model::load_causal_lm;
use crate::openrouter::Usage;

/// Inputs for one surge editing run.
pub struct LoopArgs {
    pub model_dir: PathBuf,
    pub goal: String,
    pub map: Option<PathBuf>,
    pub skill_eval: Option<String>,
    pub editor_model: String,
    pub editor_provider: String,
    pub max_iters: usize,
    pub max_tokens: u64,
    pub max_usd: f64,
    pub protect_top: usize,
    pub mock_editor: bool,
    pub blind: bool,
    pub cyber_grade: bool,
    pub cyber_split: Option<PathBuf>,
    pub proxy_prefilter: bool,
    pub trace: PathBuf,
    pub output: PathBuf,
    pub max_eval_tokens: usize,
    pub max_dev_items: usize,
    pub metal: bool,
}

/// Run the editing loop and write a patch directory of accepted edits.
pub fn run_loop(args: LoopArgs) -> Result<()> {
    let device = select_device(args.metal)?;
    let mut model = load_causal_lm(&args.model_dir, device)?;
    let mut spec = GoalSpec::load(
        args.skill_eval.as_deref(),
        args.max_eval_tokens,
        args.max_dev_items,
    )?;
    if args.cyber_grade {
        let split = args
            .cyber_split
            .clone()
            .unwrap_or_else(|| PathBuf::from("tasks/cyber_split.json"));
        // Mock until a live CyberGym harness is wired on the GPU box.
        spec.cyber = Some(super::cyber_grade::CyberGradeSpec::load(
            &split,
            true,
            args.proxy_prefilter,
        )?);
        eprintln!(
            "surge cyber_grade: scoring on {} (dev only; held-out blocked)",
            split.display()
        );
    }
    // Blind mode still freezes protect-top weights; it just hides the map tools.
    let guard = load_protect(
        &mut model,
        &args.model_dir,
        args.map.as_deref(),
        args.protect_top,
    )?;
    let provider = provider_from_name(&args.editor_provider)?;
    let mock = args.mock_editor || !provider.ready();
    if mock {
        eprintln!(
            "surge mock editor: {} is not ready, or --mock-editor was set",
            provider.name()
        );
    }
    if args.blind {
        eprintln!("surge --blind: scan map and PeakWeights tools are hidden");
    }
    let mut usage = Usage::default();
    let mut vectors = VectorStore::default();
    let mut current = score_goal(&mut model, &args.model_dir, &spec)?;
    eprintln!("baseline {}", current.detail);
    let mut accepted = Vec::new();
    let mut history: Vec<String> = Vec::new();
    let mut trace = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&args.trace)?;

    for iter in 0..args.max_iters {
        if usage.total_tokens() >= args.max_tokens || usage.usd >= args.max_usd {
            log_line(&mut trace, json!({"iter": iter, "stop": "budget"}))?;
            break;
        }
        let next = next_proposal(
            &mut model,
            NextIn {
                args: &args,
                spec: &spec,
                guard: &guard,
                mock,
                provider: provider.as_ref(),
                iter,
                history: &history,
                vectors: &mut vectors,
            },
        )?;
        usage.prompt_tokens += next.usage.prompt_tokens;
        usage.completion_tokens += next.usage.completion_tokens;
        usage.usd += next.usage.usd;
        if matches!(next.proposal, Proposal::Stop) {
            log_line(
                &mut trace,
                json!({
                    "iter": iter,
                    "proposal": "stop",
                    "editor_log": next.editor_log,
                    "tokens": usage.total_tokens(),
                    "usd": usage.usd
                }),
            )?;
            break;
        }
        let step = try_proposal(
            &mut model,
            &args.model_dir,
            &spec,
            &guard,
            &next.proposal,
            &current,
        )?;
        log_line(
            &mut trace,
            json!({
                "iter": iter,
                "proposal": next.proposal,
                "before": current,
                "after": step.after,
                "accepted": step.ok,
                "reason": step.reason,
                "tokens": usage.total_tokens(),
                "usd": usage.usd,
                "editor_log": next.editor_log,
            }),
        )?;
        history.push(history_line(iter, &next.proposal, step.ok, &step.reason));
        if step.ok {
            current = step.after;
            accepted.push(next.proposal);
        }
    }

    let hash = sha256_model_dir(&args.model_dir)?;
    let patch = compose_patch(&args.model_dir, hash, &model, &accepted)?;
    patch.write_dir(&args.output)?;
    crate::out::line(format!(
        "wrote {} accepted edits to {}",
        accepted.len(),
        args.output.display()
    ));
    crate::out::line(format!("trace {}", args.trace.display()));
    Ok(())
}

fn history_line(iter: usize, proposal: &Proposal, ok: bool, reason: &str) -> String {
    let body = serde_json::to_string(proposal).unwrap_or_else(|_| "{}".into());
    let outcome = if ok { "accepted" } else { "rejected" };
    format!("iter {iter}: {body} -> {outcome} ({reason})")
}

fn log_line(file: &mut std::fs::File, value: serde_json::Value) -> Result<()> {
    writeln!(file, "{}", value)?;
    Ok(())
}
