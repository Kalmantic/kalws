//! Group knockout, neuron knockout, and shortlist summaries.

use rayon::prelude::*;

use super::knockout::{KnockoutResult, ShortlistReport};
use super::peakweights::CriticalWeight;
use crate::error::Result;
use crate::eval::{score_text, EvalScore};
use crate::model::CausalLm;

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
