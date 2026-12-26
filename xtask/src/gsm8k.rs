//! Import a short GSM8K subset into tasks/math.jsonl.
//!
//! GSM8K is MIT-licensed (Copyright 2021 OpenAI). This keeps questions of at
//! most 180 characters whose final answer is a plain number, then takes the
//! first 100 train items as dev and the first 200 test items as held-out.

use std::fs;
use std::path::Path;

use serde::Serialize;
use serde_json::Value;

const MAX_QUESTION: usize = 180;
const DEV_N: usize = 100;
const HELD_N: usize = 200;

/// One kalws JSONL math item.
#[derive(Serialize)]
struct MathItem {
    id: String,
    task: &'static str,
    split: &'static str,
    kind: &'static str,
    prompt: String,
    answer: String,
}

pub fn run(train: &Path, test: &Path, out: &Path) -> Result<(), String> {
    let mut items = Vec::new();
    items.extend(take_split(train, "dev", DEV_N)?);
    items.extend(take_split(test, "heldout", HELD_N)?);
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let mut text = String::new();
    for item in &items {
        text.push_str(&serde_json::to_string(item).map_err(|e| e.to_string())?);
        text.push('\n');
    }
    fs::write(out, text).map_err(|e| e.to_string())?;
    println!("wrote {} items to {}", items.len(), out.display());
    Ok(())
}

fn take_split(path: &Path, split: &'static str, n: usize) -> Result<Vec<MathItem>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if out.len() == n {
            break;
        }
        let row: Value =
            serde_json::from_str(line).map_err(|e| format!("{}:{i}: {e}", path.display()))?;
        let question = row["question"].as_str().unwrap_or("").trim();
        let answer = final_number(row["answer"].as_str().unwrap_or(""));
        if question.is_empty() || question.len() > MAX_QUESTION {
            continue;
        }
        let Some(answer) = answer else {
            continue;
        };
        out.push(MathItem {
            id: format!("gsm8k-{split}-{}", out.len() + 1),
            task: "math",
            split,
            kind: "exact",
            prompt: question.to_string(),
            answer,
        });
    }
    if out.len() < n {
        return Err(format!(
            "{}: only {} short numeric items, need {n}",
            path.display(),
            out.len()
        ));
    }
    Ok(out)
}

/// GSM8K stores the final answer after `####`.
fn final_number(answer: &str) -> Option<String> {
    let raw = answer.rsplit("####").next()?.trim().replace(',', "");
    if raw.is_empty() {
        return None;
    }
    let ok = raw
        .chars()
        .all(|c| c.is_ascii_digit() || c == '-' || c == '.');
    if ok && raw.chars().any(|c| c.is_ascii_digit()) {
        Some(raw)
    } else {
        None
    }
}
