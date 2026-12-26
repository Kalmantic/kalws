//! JSONL task loader for multiple-choice and exact-match items.

use serde::{Deserialize, Serialize};

use crate::error::{KalwsError, Result};
use crate::eval::{encode, load_tokenizer, token_preds};
use crate::model::CausalLm;

/// One eval item.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskItem {
    pub id: String,
    pub task: String,
    pub split: String,
    pub kind: String,
    pub prompt: String,
    #[serde(default)]
    pub choices: Vec<String>,
    pub answer: String,
}

/// Per-item result after scoring a model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ItemResult {
    pub id: String,
    pub task: String,
    pub split: String,
    pub correct: bool,
    pub predicted: String,
    pub answer: String,
}

pub fn load_jsonl(path: &std::path::Path) -> Result<Vec<TaskItem>> {
    let text = std::fs::read_to_string(path)?;
    let mut items = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let item: TaskItem = serde_json::from_str(line)
            .map_err(|e| KalwsError::msg(format!("{}:{}: {e}", path.display(), i + 1)))?;
        items.push(item);
    }
    Ok(items)
}

pub fn load_task_dir(dir: &std::path::Path) -> Result<Vec<TaskItem>> {
    let mut items = Vec::new();
    if !dir.exists() {
        return Ok(items);
    }
    let mut paths: Vec<_> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("jsonl"))
        .collect();
    paths.sort();
    for path in paths {
        items.extend(load_jsonl(&path)?);
    }
    Ok(items)
}

pub fn normalize_answer(text: &str) -> String {
    text.trim()
        .trim_matches(|c: char| c == '.' || c == '"' || c == '\'')
        .to_lowercase()
}

/// Score one item. MCQ uses choice log-likelihood.
/// Exact match is teacher-forced: one forward of prompt + answer.
pub fn score_item(
    model: &mut dyn CausalLm,
    model_dir: &std::path::Path,
    item: &TaskItem,
    max_tokens: usize,
) -> Result<ItemResult> {
    let tokenizer = load_tokenizer(model_dir)?;
    let (correct, predicted) = if item.kind == "mcq" {
        let predicted = pick_choice(model, &tokenizer, item, max_tokens)?;
        let correct = normalize_answer(&predicted) == normalize_answer(&item.answer);
        (correct, predicted)
    } else {
        teacher_forced(model, &tokenizer, item, max_tokens)?
    };
    Ok(ItemResult {
        id: item.id.clone(),
        task: item.task.clone(),
        split: item.split.clone(),
        correct,
        predicted,
        answer: item.answer.clone(),
    })
}

/// One forward pass. Correct when every answer token is the model's argmax.
fn teacher_forced(
    model: &mut dyn CausalLm,
    tokenizer: &tokenizers::Tokenizer,
    item: &TaskItem,
    max_tokens: usize,
) -> Result<(bool, String)> {
    let prompt_ids = encode(tokenizer, &item.prompt, max_tokens)?;
    let full = format!("{} {}", item.prompt, item.answer);
    let full_ids = encode(tokenizer, &full, max_tokens)?;
    let preds = token_preds(model, &full_ids)?;
    let start = prompt_ids.len().saturating_sub(1).min(preds.len());
    let mut ok = full_ids.len() > prompt_ids.len();
    let mut pred_ids = Vec::new();
    for t in start..preds.len() {
        pred_ids.push(preds[t] as u32);
        if preds[t] as u32 != full_ids[t + 1] {
            ok = false;
        }
    }
    let predicted = tokenizer.decode(&pred_ids, true).unwrap_or_default();
    Ok((ok, predicted.trim().to_string()))
}

fn pick_choice(
    model: &mut dyn CausalLm,
    tokenizer: &tokenizers::Tokenizer,
    item: &TaskItem,
    max_tokens: usize,
) -> Result<String> {
    let mut best = (f64::NEG_INFINITY, String::new());
    for choice in &item.choices {
        let text = format!("{} {}", item.prompt, choice);
        let ids = encode(tokenizer, &text, max_tokens)?;
        let nlls = crate::eval::token_nlls(model, &ids)?;
        // Prefer the choice with the lowest mean NLL on the full prompt+choice string.
        let mean = nlls.iter().sum::<f64>() / nlls.len().max(1) as f64;
        let score = -mean;
        if score > best.0 {
            best = (score, choice.clone());
        }
    }
    Ok(best.1)
}
