//! Teacher-forced loss and perplexity on a short text.

use candle_core::DType;
use tokenizers::Tokenizer;

use crate::error::{KalwsError, Result};
use crate::model::CausalLm;

/// Mean next-token NLL and perplexity.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EvalScore {
    pub tokens: usize,
    pub nll: f64,
    pub ppl: f64,
}

/// Load a Hugging Face tokenizer.json from a model folder.
pub fn load_tokenizer(model_dir: &std::path::Path) -> Result<Tokenizer> {
    Tokenizer::from_file(model_dir.join("tokenizer.json"))
        .map_err(|e| KalwsError::msg(format!("tokenizer: {e}")))
}

/// Encode text, optionally truncating to `max_tokens`.
pub fn encode(tokenizer: &Tokenizer, text: &str, max_tokens: usize) -> Result<Vec<u32>> {
    let enc = tokenizer
        .encode(text, false)
        .map_err(|e| KalwsError::msg(format!("tokenize: {e}")))?;
    let mut ids = enc.get_ids().to_vec();
    if ids.len() > max_tokens {
        ids.truncate(max_tokens);
    }
    if ids.len() < 2 {
        return Err(KalwsError::msg("eval text is too short after tokenization"));
    }
    Ok(ids)
}

/// PeakWeights dummy input: the string "0 1 2 ... 15".
pub fn peakweights_dummy_text() -> String {
    (0..16).map(|i| i.to_string()).collect::<Vec<_>>().join(" ")
}

/// A few generic prompts used when the caller does not pass `--prompt`.
pub fn default_generic_prompts() -> Vec<String> {
    vec![
        peakweights_dummy_text(),
        "The capital of France is".into(),
        "def add(a, b):".into(),
        "In machine learning, a weight is".into(),
    ]
}

/// Compute mean NLL / PPL for one token sequence.
pub fn score_tokens(model: &mut dyn CausalLm, ids: &[u32]) -> Result<EvalScore> {
    let logits = model.forward_logits(ids)?;
    let logits = logits.to_dtype(DType::F32)?;
    let (seq, vocab) = logits.dims2()?;
    let data = logits.flatten_all()?.to_vec1::<f32>()?;
    let mut nll_sum = 0.0f64;
    let mut count = 0usize;
    // Position t predicts token t+1.
    for t in 0..seq - 1 {
        let row = &data[t * vocab..(t + 1) * vocab];
        let target = ids[t + 1] as usize;
        if target >= vocab {
            return Err(KalwsError::msg("token id is outside the vocab"));
        }
        nll_sum += neg_log_softmax(row, target);
        count += 1;
    }
    let nll = nll_sum / count as f64;
    Ok(EvalScore {
        tokens: count,
        nll,
        ppl: nll.exp(),
    })
}

/// Score a text file or inline string.
pub fn score_text(
    model: &mut dyn CausalLm,
    tokenizer: &Tokenizer,
    text: &str,
    max_tokens: usize,
) -> Result<EvalScore> {
    let ids = encode(tokenizer, text, max_tokens)?;
    score_tokens(model, &ids)
}

/// Mean NLL over several probe lines. Empty lines are skipped.
pub fn score_probes(
    model: &mut dyn CausalLm,
    tokenizer: &Tokenizer,
    probes: &[String],
    max_tokens: usize,
) -> Result<EvalScore> {
    let mut nll_sum = 0.0;
    let mut tokens = 0usize;
    for probe in probes {
        if probe.trim().is_empty() {
            continue;
        }
        let s = score_text(model, tokenizer, probe, max_tokens)?;
        nll_sum += s.nll * s.tokens as f64;
        tokens += s.tokens;
    }
    if tokens == 0 {
        return Err(KalwsError::msg("probe set is empty"));
    }
    let nll = nll_sum / tokens as f64;
    Ok(EvalScore {
        tokens,
        nll,
        ppl: nll.exp(),
    })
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

/// Read a probe file: one prompt per line.
pub fn read_lines(path: &std::path::Path) -> Result<Vec<String>> {
    let text = std::fs::read_to_string(path)?;
    Ok(text.lines().map(|s| s.to_string()).collect())
}
