//! Dump last-token logits for the HF cross-check script.

use std::path::Path;

use serde::Serialize;
use tokenizers::Tokenizer;

use crate::error::{KalwsError, Result};
use crate::eval::load_tokenizer;
use crate::hub::resolve_model;
use crate::model::{load_causal_lm, select_device, CausalLm};

#[derive(Serialize)]
struct PromptLogits {
    text: String,
    logits: Vec<f32>,
}

#[derive(Serialize)]
struct Dump {
    prompts: Vec<PromptLogits>,
}

/// Encode without the eval min-length guard (a single token still has last-logits).
fn encode_any(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    let enc = tokenizer
        .encode(text, false)
        .map_err(|e| KalwsError::msg(format!("tokenize: {e}")))?;
    let ids = enc.get_ids().to_vec();
    if ids.is_empty() {
        return Err(KalwsError::msg("prompt tokenized to empty"));
    }
    Ok(ids)
}

/// Run a few prompts and write `{prompts:[{text, logits}]}` for the compare script.
pub fn dump_logits(
    model: &str,
    prompts: &[String],
    output: &Path,
    metal: bool,
) -> Result<()> {
    let dir = resolve_model(model)?;
    let device = select_device(metal)?;
    let tokenizer = load_tokenizer(&dir)?;
    let mut lm = load_causal_lm(&dir, device)?;
    let mut rows = Vec::new();
    for text in prompts {
        let ids = encode_any(&tokenizer, text)?;
        let logits = lm.forward_logits(&ids)?;
        let seq = logits.dim(0)?;
        let last = logits.get(seq - 1)?.to_vec1::<f32>()?;
        rows.push(PromptLogits {
            text: text.clone(),
            logits: last,
        });
    }
    let dump = Dump { prompts: rows };
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(output, serde_json::to_string(&dump)?)?;
    crate::out::line(format!("wrote {}", output.display()));
    Ok(())
}
