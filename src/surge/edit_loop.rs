//! Frontier-model editing loop: propose, apply, eval, accept or rollback.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::json;

use super::compose::compose_patch;
use super::goal::{accept, score_goal, GoalSpec};
use super::guard::{load_protect, proposal_touches};
use super::live::live_proposal;
use super::memory::{apply_proposal, restore, snapshot, validate_proposal};
use super::mock::mock_proposal;
use super::proposal::Proposal;
use super::tools::ToolCtx;
use crate::error::Result;
use crate::hash::sha256_model_dir;
use crate::model::qwen2::Qwen2Model;
use crate::model::{select_device, CausalLm};
use crate::editor::provider_from_name;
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
    pub trace: PathBuf,
    pub output: PathBuf,
    pub max_eval_tokens: usize,
    pub metal: bool,
}

/// Run the editing loop and write a patch directory of accepted edits.
pub fn run_loop(args: LoopArgs) -> Result<()> {
    let device = select_device(args.metal)?;
    let mut model = Qwen2Model::load(&args.model_dir, device)?;
    let spec = GoalSpec::load(args.skill_eval.as_deref(), args.max_eval_tokens)?;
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
    let mut usage = Usage::default();
    let mut current = score_goal(&mut model, &args.model_dir, &spec)?;
    eprintln!("baseline {}", current.detail);
    let mut accepted = Vec::new();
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
        let (proposal, step_usage) =
            next_proposal(&mut model, &args, &spec, &guard, mock, provider.as_ref(), iter)?;
        usage.prompt_tokens += step_usage.prompt_tokens;
        usage.completion_tokens += step_usage.completion_tokens;
        usage.usd += step_usage.usd;
        if matches!(proposal, Proposal::Stop) {
            log_line(&mut trace, json!({"iter": iter, "proposal": "stop"}))?;
            break;
        }
        let step = try_proposal(&mut model, &args.model_dir, &spec, &guard, &proposal, &current)?;
        log_line(
            &mut trace,
            json!({
                "iter": iter,
                "proposal": proposal,
                "before": current,
                "after": step.after,
                "accepted": step.ok,
                "reason": step.reason,
                "tokens": usage.total_tokens(),
                "usd": usage.usd,
            }),
        )?;
        if step.ok {
            current = step.after;
            accepted.push(proposal);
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

struct Step {
    ok: bool,
    reason: String,
    after: super::goal::GoalScore,
}

fn try_proposal(
    model: &mut dyn CausalLm,
    model_dir: &Path,
    spec: &GoalSpec,
    guard: &super::guard::ProtectSet,
    proposal: &Proposal,
    before: &super::goal::GoalScore,
) -> Result<Step> {
    if let Err(err) = validate_proposal(model, proposal) {
        return Ok(Step {
            ok: false,
            reason: err.to_string(),
            after: before.clone(),
        });
    }
    if proposal_touches(model, proposal, guard)? {
        return Ok(Step {
            ok: false,
            reason: "proposal touches a protected PeakWeight".into(),
            after: before.clone(),
        });
    }
    let snap = snapshot(model, proposal)?;
    apply_proposal(model, proposal)?;
    let after = score_goal(model, model_dir, spec)?;
    let (ok, reason) = accept(before, &after);
    if !ok {
        restore(model, &snap)?;
    }
    Ok(Step { ok, reason, after })
}

fn next_proposal(
    model: &mut dyn CausalLm,
    args: &LoopArgs,
    spec: &GoalSpec,
    guard: &super::guard::ProtectSet,
    mock: bool,
    provider: &dyn crate::editor::EditorProvider,
    iter: usize,
) -> Result<(Proposal, Usage)> {
    if mock {
        return Ok((
            mock_proposal(model, args.map.as_deref(), guard, iter)?,
            Usage::default(),
        ));
    }
    let ctx = ToolCtx {
        model_dir: &args.model_dir,
        map_path: args.map.as_deref(),
        probes: &spec.probes,
        spec,
    };
    let mut step_usage = Usage::default();
    let proposal = live_proposal(
        model,
        &ctx,
        &args.editor_model,
        &args.goal,
        provider,
        &mut step_usage,
    )?;
    Ok((proposal, step_usage))
}

fn log_line(file: &mut std::fs::File, value: serde_json::Value) -> Result<()> {
    writeln!(file, "{}", value)?;
    Ok(())
}
