//! Group knockout, neuron knockout, and shortlist summaries.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::knockout::{KnockoutResult, ShortlistReport};
use super::peakweights::CriticalWeight;
use super::skill::SkillWeight;
use crate::error::Result;
use crate::eval::{score_probes, score_text, EvalScore};
use crate::model::CausalLm;

/// Skill-shortlist vs random-shortlist group knockout on skill vs control probes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillKnockoutReport {
    pub skill: String,
    pub weights_zeroed: usize,
    pub skill_baseline_ppl: f64,
    pub skill_delta_ppl: f64,
    pub control_baseline_ppl: f64,
    pub control_delta_ppl: f64,
    pub random_skill_delta_ppl: f64,
    pub random_control_delta_ppl: f64,
}

/// Inputs for skill-vs-control group knockout.
pub struct SkillGroupArgs<'a> {
    pub skill: &'a str,
    pub tokenizer: &'a tokenizers::Tokenizer,
    pub skill_probes: &'a [String],
    pub control_probes: &'a [String],
    pub max_tokens: usize,
    pub skill_shortlist: &'a [CriticalWeight],
    pub random_shortlist: &'a [CriticalWeight],
}

/// Convert skill-ranked weights to CriticalWeight coordinates for knockout.
pub fn skill_weights_to_critical(weights: &[SkillWeight]) -> Vec<CriticalWeight> {
    weights
        .iter()
        .map(|w| CriticalWeight {
            rank: w.rank,
            layer: None,
            tensor: w.tensor.clone(),
            row: w.row,
            col: w.col,
            value: w.value,
            score: w.specificity,
        })
        .collect()
}

/// Zero the skill shortlist together and compare skill vs control probe ΔPPL against random.
pub fn skill_group_knockout(
    model: &mut dyn CausalLm,
    args: &SkillGroupArgs<'_>,
) -> Result<SkillKnockoutReport> {
    let skill_base = score_probes(model, args.tokenizer, args.skill_probes, args.max_tokens)?;
    let ctrl_base = score_probes(model, args.tokenizer, args.control_probes, args.max_tokens)?;
    let (skill_delta, ctrl_delta) = group_knockout_pair(
        model,
        args.tokenizer,
        args.skill_probes,
        args.control_probes,
        args.max_tokens,
        args.skill_shortlist,
        &skill_base,
        &ctrl_base,
    )?;
    let (rnd_skill, rnd_ctrl) = group_knockout_pair(
        model,
        args.tokenizer,
        args.skill_probes,
        args.control_probes,
        args.max_tokens,
        args.random_shortlist,
        &skill_base,
        &ctrl_base,
    )?;
    Ok(SkillKnockoutReport {
        skill: args.skill.into(),
        weights_zeroed: args.skill_shortlist.len(),
        skill_baseline_ppl: skill_base.ppl,
        skill_delta_ppl: skill_delta,
        control_baseline_ppl: ctrl_base.ppl,
        control_delta_ppl: ctrl_delta,
        random_skill_delta_ppl: rnd_skill,
        random_control_delta_ppl: rnd_ctrl,
    })
}

#[allow(clippy::too_many_arguments)]
fn group_knockout_pair(
    model: &mut dyn CausalLm,
    tokenizer: &tokenizers::Tokenizer,
    skill_probes: &[String],
    control_probes: &[String],
    max_tokens: usize,
    shortlist: &[CriticalWeight],
    skill_base: &EvalScore,
    ctrl_base: &EvalScore,
) -> Result<(f64, f64)> {
    let mut saved = Vec::with_capacity(shortlist.len());
    for w in shortlist {
        saved.push(model.get_weight(&w.tensor, w.row, w.col)?);
        model.set_weight(&w.tensor, w.row, w.col, 0.0)?;
    }
    let after_skill = score_probes(model, tokenizer, skill_probes, max_tokens)?;
    let after_ctrl = score_probes(model, tokenizer, control_probes, max_tokens)?;
    for (w, old) in shortlist.iter().zip(saved) {
        model.set_weight(&w.tensor, w.row, w.col, old)?;
    }
    Ok((after_skill.ppl - skill_base.ppl, after_ctrl.ppl - ctrl_base.ppl))
}

/// Zero every weight in the shortlist, score once, then restore.
pub(super) fn group_knockout(
    model: &mut dyn CausalLm,
    tokenizer: &tokenizers::Tokenizer,
    eval_text: &str,
    max_tokens: usize,
    shortlist: &[CriticalWeight],
    baseline: &EvalScore,
) -> Result<f64> {
    let mut saved = Vec::with_capacity(shortlist.len());
    for w in shortlist {
        saved.push(model.get_weight(&w.tensor, w.row, w.col)?);
        model.set_weight(&w.tensor, w.row, w.col, 0.0)?;
    }
    let after = score_text(model, tokenizer, eval_text, max_tokens)?;
    for (w, old) in shortlist.iter().zip(saved) {
        model.set_weight(&w.tensor, w.row, w.col, old)?;
    }
    Ok(after.ppl - baseline.ppl)
}

/// Zero one output neuron (a full weight row), score, then restore.
pub fn knockout_neuron(
    model: &mut dyn CausalLm,
    tokenizer: &tokenizers::Tokenizer,
    eval_text: &str,
    max_tokens: usize,
    tensor: &str,
    row: usize,
    baseline: &EvalScore,
) -> Result<f64> {
    let saved = model.zero_neuron(tensor, row)?;
    let after = score_text(model, tokenizer, eval_text, max_tokens)?;
    model.restore_neuron(tensor, row, &saved)?;
    Ok(after.ppl - baseline.ppl)
}

pub(super) fn summarize(name: &str, results: Vec<KnockoutResult>) -> ShortlistReport {
    let mut deltas: Vec<f64> = results.iter().map(|r| r.delta_ppl).collect();
    deltas.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mean = if deltas.is_empty() {
        0.0
    } else {
        deltas.iter().sum::<f64>() / deltas.len() as f64
    };
    let median = if deltas.is_empty() {
        0.0
    } else {
        deltas[deltas.len() / 2]
    };
    let confirmed = results.iter().filter(|r| r.confirmed_critical).count();
    ShortlistReport {
        name: name.into(),
        mean_delta_ppl: mean,
        median_delta_ppl: median,
        confirmed,
        group_delta_ppl: 0.0,
        results,
    }
}

/// Parallel helper used by tests: apply a function over a shortlist of ids.
#[allow(dead_code)]
pub fn parallel_ids(n: usize) -> Vec<usize> {
    (0..n).into_par_iter().collect()
}
