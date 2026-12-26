//! One surge iteration: ask for a proposal, then accept or roll it back.

use std::path::Path;

use super::edit_loop::LoopArgs;
use super::goal::{accept, score_goal, GoalScore, GoalSpec};
use super::guard::{proposal_hit, ProtectSet};
use super::live::live_proposal;
use super::memory::{apply_proposal, restore, snapshot, validate_proposal};
use super::mock::mock_proposal;
use super::proposal::Proposal;
use super::tools::ToolCtx;
use super::vectors::VectorStore;
use crate::editor::EditorProvider;
use crate::error::Result;
use crate::model::CausalLm;
use crate::openrouter::Usage;

pub struct Step {
    pub ok: bool,
    pub reason: String,
    pub after: GoalScore,
}

pub struct NextOut {
    pub proposal: Proposal,
    pub usage: Usage,
    pub editor_log: Vec<serde_json::Value>,
}

pub fn try_proposal(
    model: &mut dyn CausalLm,
    model_dir: &Path,
    spec: &GoalSpec,
    guard: &ProtectSet,
    proposal: &Proposal,
    before: &GoalScore,
) -> Result<Step> {
    if let Err(err) = validate_proposal(model, proposal) {
        return Ok(Step {
            ok: false,
            reason: err.to_string(),
            after: before.clone(),
        });
    }
    if let Some((tensor, row, col)) = proposal_hit(model, proposal, guard)? {
        return Ok(Step {
            ok: false,
            reason: format!("proposal touches protected PeakWeight {tensor}[{row}, {col}]"),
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

/// Inputs for one proposal request.
pub struct NextIn<'a> {
    pub args: &'a LoopArgs,
    pub spec: &'a GoalSpec,
    pub guard: &'a ProtectSet,
    pub mock: bool,
    pub provider: &'a dyn EditorProvider,
    pub iter: usize,
    pub history: &'a [String],
    pub vectors: &'a mut VectorStore,
}

pub fn next_proposal(model: &mut dyn CausalLm, input: NextIn<'_>) -> Result<NextOut> {
    if input.mock {
        return Ok(NextOut {
            proposal: mock_proposal(
                model,
                input.args.map.as_deref(),
                input.guard,
                input.iter,
                input.args.blind,
            )?,
            usage: Usage::default(),
            editor_log: Vec::new(),
        });
    }
    let control: Vec<String> = Vec::new();
    let mut ctx = ToolCtx {
        model_dir: &input.args.model_dir,
        // Blind mode refuses to hand the scan map to the editor.
        map_path: if input.args.blind {
            None
        } else {
            input.args.map.as_deref()
        },
        probes: &input.spec.probes,
        control_probes: &control,
        spec: input.spec,
        protect: input.guard,
        vectors: input.vectors,
        blind: input.args.blind,
    };
    let mut usage = Usage::default();
    let (proposal, editor_log) = live_proposal(
        model,
        &mut ctx,
        &input.args.editor_model,
        &input.args.goal,
        input.provider,
        &mut usage,
        input.history,
    )?;
    Ok(NextOut {
        proposal,
        usage,
        editor_log,
    })
}
