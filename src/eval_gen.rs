//! Chunked scoring and greedy decode for longer evals and exact-match tasks.

use candle_core::DType;

use crate::error::{KalwsError, Result};
use crate::eval::EvalScore;
use crate::model::CausalLm;

/// Score token ids in windows so a long eval does not need one huge forward pass.
pub fn score_ids_chunked(
    model: &mut dyn CausalLm,
    ids: &[u32],
    window: usize,
) -> Result<(EvalScore, Vec<f64>)> {
    let window = window.max(2);
    let mut nlls = Vec::new();
    let mut start = 0usize;
    while start + 1 < ids.len() {
        let end = (start + window).min(ids.len());
        nlls.extend(token_nlls(model, &ids[start..end])?);
        start = end;
    }
    if nlls.is_empty() {
        return Err(KalwsError::msg("eval text is too short after tokenization"));
    }
    let nll = nlls.iter().sum::<f64>() / nlls.len() as f64;
    Ok((
        EvalScore {
            tokens: nlls.len(),
            nll,
            ppl: nll.exp(),
        },
        nlls,
    ))
}

/// Next-token NLLs for one contiguous id sequence.
pub fn token_nlls(model: &mut dyn CausalLm, ids: &[u32]) -> Result<Vec<f64>> {
    let logits = model.forward_logits(ids)?;
    let logits = logits.to_dtype(DType::F32)?;
    let (seq, vocab) = logits.dims2()?;
    let data = logits.flatten_all()?.to_vec1::<f32>()?;
    let mut out = Vec::with_capacity(seq.saturating_sub(1));
    for t in 0..seq - 1 {
        let row = &data[t * vocab..(t + 1) * vocab];
        let target = ids[t + 1] as usize;
        if target >= vocab {
            return Err(KalwsError::msg("token id is outside the vocab"));
        }
        out.push(neg_log_softmax(row, target));
    }
    Ok(out)
}

/// Greedy decode up to `max_new` tokens. Used by exact-match tasks.
pub fn generate_greedy(
    model: &mut dyn CausalLm,
    prompt_ids: &[u32],
    max_new: usize,
) -> Result<Vec<u32>> {
    let mut ids = prompt_ids.to_vec();
    for _ in 0..max_new {
        let logits = model.forward_logits(&ids)?;
        let logits = logits.to_dtype(DType::F32)?;
        let (seq, vocab) = logits.dims2()?;
        let data = logits.flatten_all()?.to_vec1::<f32>()?;
        let row = &data[(seq - 1) * vocab..seq * vocab];
        let next = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
        ids.push(next);
    }
    Ok(ids[prompt_ids.len()..].to_vec())
}

/// Next-token predictions, used by check to count rescues and regressions.
pub fn token_preds(model: &mut dyn CausalLm, ids: &[u32]) -> Result<Vec<usize>> {
    let logits = model.forward_logits(ids)?;
    let logits = logits.to_dtype(DType::F32)?;
    let (seq, vocab) = logits.dims2()?;
    let data = logits.flatten_all()?.to_vec1::<f32>()?;
    let mut out = Vec::with_capacity(seq.saturating_sub(1));
    for t in 0..seq - 1 {
        let row = &data[t * vocab..(t + 1) * vocab];
        let pred = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0);
        out.push(pred);
    }
    Ok(out)
}

fn neg_log_softmax(row: &[f32], target: usize) -> f64 {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f64;
    for &v in row {
        sum += ((v - max) as f64).exp();
    }
    let log_z = (max as f64) + sum.ln();
    log_z - row[target] as f64
}
