//! Per-item and per-token rescues versus regressions.

use serde::Serialize;

use crate::error::Result;
use crate::eval::{encode, token_preds};
use crate::model::CausalLm;
use crate::tasks::{score_item, ItemResult, TaskItem};

/// One item that flipped between baseline and patched.
#[derive(Debug, Clone, Serialize)]
pub struct Flip {
    pub id: String,
    pub split: String,
    pub baseline_correct: bool,
    pub patched_correct: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct FlipCounts {
    pub rescues: usize,
    pub regressions: usize,
    pub flips: Vec<Flip>,
}

/// Score items on two models and count rescues and regressions.
pub fn item_flips(
    base: &mut dyn CausalLm,
    edited: &mut dyn CausalLm,
    model_dir: &std::path::Path,
    items: &[TaskItem],
    max_tokens: usize,
) -> Result<(Vec<ItemResult>, Vec<ItemResult>, FlipCounts)> {
    let mut a = Vec::new();
    let mut b = Vec::new();
    let mut flips = Vec::new();
    let mut rescues = 0;
    let mut regressions = 0;
    for item in items {
        let ra = score_item(base, model_dir, item, max_tokens)?;
        let rb = score_item(edited, model_dir, item, max_tokens)?;
        if !ra.correct && rb.correct {
            rescues += 1;
            flips.push(flip(&ra, &rb));
        }
        if ra.correct && !rb.correct {
            regressions += 1;
            flips.push(flip(&ra, &rb));
        }
        a.push(ra);
        b.push(rb);
    }
    Ok((
        a,
        b,
        FlipCounts {
            rescues,
            regressions,
            flips,
        },
    ))
}

/// Token-level next-token rescues and regressions, scored in 256-token windows.
pub fn token_flips(
    base: &mut dyn CausalLm,
    edited: &mut dyn CausalLm,
    tokenizer: &tokenizers::Tokenizer,
    text: &str,
    max_tokens: usize,
) -> Result<(usize, usize)> {
    let ids = encode(tokenizer, text, max_tokens)?;
    let mut rescues = 0;
    let mut regressions = 0;
    let mut start = 0usize;
    while start + 1 < ids.len() {
        let end = (start + 256).min(ids.len());
        let window = &ids[start..end];
        let pa = token_preds(base, window)?;
        let pb = token_preds(edited, window)?;
        for t in 0..window.len() - 1 {
            let target = window[t + 1] as usize;
            let a_ok = pa[t] == target;
            let b_ok = pb[t] == target;
            if !a_ok && b_ok {
                rescues += 1;
            }
            if a_ok && !b_ok {
                regressions += 1;
            }
        }
        start = end;
    }
    Ok((rescues, regressions))
}

fn flip(a: &ItemResult, b: &ItemResult) -> Flip {
    Flip {
        id: a.id.clone(),
        split: a.split.clone(),
        baseline_correct: a.correct,
        patched_correct: b.correct,
    }
}

pub fn accuracy(results: &[ItemResult]) -> f64 {
    if results.is_empty() {
        return 0.0;
    }
    results.iter().filter(|r| r.correct).count() as f64 / results.len() as f64
}
