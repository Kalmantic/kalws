//! Teacher-forced loss and perplexity.

use tokenizers::Tokenizer;

use crate::error::{KalwsError, Result};
use crate::eval_gen::score_ids_chunked;
use crate::model::CausalLm;

pub use crate::eval_gen::{generate_greedy, score_ids_chunked as score_ids, token_nlls, token_preds};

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
    let nlls = crate::eval_gen::token_nlls(model, ids)?;
    if nlls.is_empty() {
        return Err(KalwsError::msg("eval text is too short after tokenization"));
    }
    let nll = nlls.iter().sum::<f64>() / nlls.len() as f64;
    Ok(EvalScore {
        tokens: nlls.len(),
        nll,
        ppl: nll.exp(),
    })
}

/// Score a text file or inline string.
/// Long texts are scored in windows of 256 tokens, up to `max_tokens`.
pub fn score_text(
    model: &mut dyn CausalLm,
    tokenizer: &Tokenizer,
    text: &str,
    max_tokens: usize,
) -> Result<EvalScore> {
    let (score, _) = score_text_nlls(model, tokenizer, text, max_tokens)?;
    Ok(score)
}

/// Same as `score_text`, and also return each next-token NLL.
pub fn score_text_nlls(
    model: &mut dyn CausalLm,
    tokenizer: &Tokenizer,
    text: &str,
    max_tokens: usize,
) -> Result<(EvalScore, Vec<f64>)> {
    let ids = encode(tokenizer, text, max_tokens)?;
    score_ids_chunked(model, &ids, 256)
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

/// Read a probe file: one prompt per line.
pub fn read_lines(path: &std::path::Path) -> Result<Vec<String>> {
    let text = std::fs::read_to_string(path)?;
    Ok(text.lines().map(|s| s.to_string()).collect())
}
