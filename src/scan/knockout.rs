//! Knockout harness: zero a weight, measure PPL change, restore it.

use serde::{Deserialize, Serialize};

use super::peakweights::CriticalWeight;
use crate::error::Result;
use crate::eval::{score_probes, score_text, EvalScore};
use crate::model::CausalLm;

/// Result of knocking out one shortlisted weight.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnockoutResult {
    pub tensor: String,
    pub row: usize,
    pub col: usize,
    pub baseline_ppl: f64,
    pub knockout_ppl: f64,
    pub delta_ppl: f64,
    pub probe_delta_ppl: Option<f64>,
    pub confirmed_critical: bool,
}

/// Summary of one shortlist family.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShortlistReport {
    pub name: String,
    pub mean_delta_ppl: f64,
    pub median_delta_ppl: f64,
    pub confirmed: usize,
    /// PPL change when every weight in the shortlist is zeroed together.
    pub group_delta_ppl: f64,
    pub results: Vec<KnockoutResult>,
}

/// Shared inputs for one knockout sweep.
pub struct SweepArgs<'a> {
    pub tokenizer: &'a tokenizers::Tokenizer,
    pub eval_text: &'a str,
    pub probes: Option<&'a [String]>,
    pub max_tokens: usize,
    pub baseline: &'a EvalScore,
    pub probe_baseline: Option<&'a EvalScore>,
    pub confirm_threshold: f64,
}

/// Inputs for the PeakWeights vs magnitude vs random comparison.
pub struct CompareArgs<'a> {
    pub tokenizer: &'a tokenizers::Tokenizer,
    pub eval_text: &'a str,
    pub probes: Option<&'a [String]>,
    pub max_tokens: usize,
    pub peak: &'a [CriticalWeight],
    pub magnitude: &'a [CriticalWeight],
    pub random: &'a [CriticalWeight],
}

/// Zero each weight in turn and record the PPL change.
/// Knockouts run one after another on a single model so we never keep
/// two full copies in RAM. Scoring of the shortlist itself is parallel.
pub fn sweep_shortlist(
    model: &mut dyn CausalLm,
    args: &SweepArgs<'_>,
    shortlist: &[CriticalWeight],
) -> Result<ShortlistReport> {
    let mut results = Vec::with_capacity(shortlist.len());
    for w in shortlist {
        let old = model.get_weight(&w.tensor, w.row, w.col)?;
        model.set_weight(&w.tensor, w.row, w.col, 0.0)?;
        let after = score_text(model, args.tokenizer, args.eval_text, args.max_tokens)?;
        let probe_delta = if let (Some(probes), Some(base)) = (args.probes, args.probe_baseline) {
            let p = score_probes(model, args.tokenizer, probes, args.max_tokens)?;
            Some(p.ppl - base.ppl)
        } else {
            None
        };
        model.set_weight(&w.tensor, w.row, w.col, old)?;
        let delta = after.ppl - args.baseline.ppl;
        results.push(KnockoutResult {
            tensor: w.tensor.clone(),
            row: w.row,
            col: w.col,
            baseline_ppl: args.baseline.ppl,
            knockout_ppl: after.ppl,
            delta_ppl: delta,
            probe_delta_ppl: probe_delta,
            confirmed_critical: delta > args.confirm_threshold,
        });
    }
    Ok(summarize("shortlist", results))
}

/// Compare PeakWeights, magnitude, and random shortlists of the same size.
pub fn compare_shortlists(
    model: &mut dyn CausalLm,
    args: &CompareArgs<'_>,
) -> Result<(EvalScore, Vec<ShortlistReport>)> {
    let baseline = score_text(model, args.tokenizer, args.eval_text, args.max_tokens)?;
    let probe_baseline = if let Some(probes) = args.probes {
        Some(score_probes(
            model,
            args.tokenizer,
            probes,
            args.max_tokens,
        )?)
    } else {
        None
    };

    // First sweep random so we can set a confirmation threshold from noise.
    let random_args = SweepArgs {
        tokenizer: args.tokenizer,
        eval_text: args.eval_text,
        probes: args.probes,
        max_tokens: args.max_tokens,
        baseline: &baseline,
        probe_baseline: probe_baseline.as_ref(),
        confirm_threshold: f64::INFINITY,
    };
    let random_report = sweep_shortlist(model, &random_args, args.random)?;
    // Confirm a weight only if zeroing it hurts more than the worst random knockout.
    let threshold = random_report
        .results
        .iter()
        .map(|r| r.delta_ppl)
        .fold(0.0_f64, f64::max);

    let scored = SweepArgs {
        confirm_threshold: threshold,
        ..random_args
    };
    let mut peak_report = sweep_shortlist(model, &scored, args.peak)?;
    peak_report.name = "peakweights".into();

    let mut mag_report = sweep_shortlist(model, &scored, args.magnitude)?;
    mag_report.name = "magnitude".into();

    let mut rnd = random_report;
    rnd.name = "random".into();
    for r in &mut rnd.results {
        r.confirmed_critical = r.delta_ppl > threshold;
    }
    rnd.confirmed = rnd.results.iter().filter(|r| r.confirmed_critical).count();

    peak_report.group_delta_ppl = group_knockout(
        model,
        args.tokenizer,
        args.eval_text,
        args.max_tokens,
        args.peak,
        &baseline,
    )?;
    mag_report.group_delta_ppl = group_knockout(
        model,
        args.tokenizer,
        args.eval_text,
        args.max_tokens,
        args.magnitude,
        &baseline,
    )?;
    rnd.group_delta_ppl = group_knockout(
        model,
        args.tokenizer,
        args.eval_text,
        args.max_tokens,
        args.random,
        &baseline,
    )?;

    Ok((baseline, vec![peak_report, mag_report, rnd]))
}

use super::knockout_ops::{group_knockout, summarize};
pub use super::knockout_ops::{
    knockout_neuron, parallel_ids, skill_group_knockout, skill_weights_to_critical,
    SkillGroupArgs, SkillKnockoutReport,
};
