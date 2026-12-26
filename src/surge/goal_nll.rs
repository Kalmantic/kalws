//! Mean answer-token NLL. Used as the continuous surge goal.

use crate::error::Result;
use crate::eval::{encode, token_nlls};
use crate::model::CausalLm;
use crate::tasks::TaskItem;

/// Mean NLL per token of the correct answer, averaged over items.
/// The answer is scored as the continuation `" <answer>"` after the prompt.
pub fn answer_nll(
    model: &mut dyn CausalLm,
    tokenizer: &tokenizers::Tokenizer,
    items: &[TaskItem],
    max_tokens: usize,
) -> Result<f64> {
    if items.is_empty() {
        return Ok(0.0);
    }
    let mut total = 0.0;
    let mut n = 0usize;
    for item in items {
        let prompt_ids = encode(tokenizer, &item.prompt, max_tokens)?;
        let full = format!("{} {}", item.prompt, item.answer);
        let full_ids = encode(tokenizer, &full, max_tokens)?;
        let nlls = token_nlls(model, &full_ids)?;
        // nlls[t] scores token t+1, so answer tokens start at index prompt_len-1.
        let start = prompt_ids.len().saturating_sub(1).min(nlls.len());
        let tail = &nlls[start..];
        if tail.is_empty() {
            continue;
        }
        total += tail.iter().sum::<f64>() / tail.len() as f64;
        n += 1;
    }
    Ok(total / n.max(1) as f64)
}
