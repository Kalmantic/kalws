//! `kalws check`: before/after eval, rescues vs regressions, random control.
//!
//! Phase 1 implements the core comparison. A full held-out suite can grow later.

use std::path::PathBuf;

use serde::Serialize;

use crate::error::Result;
use crate::eval::{load_tokenizer, score_text};
use crate::hub::resolve_model;
use crate::model::qwen2::Qwen2Model;
use crate::model::{select_device, CausalLm};
use crate::surge::patch::{apply_patch, KwsPatch};

pub struct CheckArgs {
    pub model: String,
    pub patch: PathBuf,
    pub eval_text: Option<PathBuf>,
    pub max_tokens: usize,
    pub metal: bool,
}

#[derive(Serialize)]
struct CheckReport {
    baseline_ppl: f64,
    patched_ppl: f64,
    random_ppl: f64,
    delta_ppl: f64,
    rescues: usize,
    regressions: usize,
    rollback: bool,
    note: String,
}

pub fn run_check(args: CheckArgs) -> Result<()> {
    let dir = resolve_model(&args.model)?;
    let device = select_device(args.metal)?;
    let text = if let Some(path) = &args.eval_text {
        std::fs::read_to_string(path)?
    } else {
        std::fs::read_to_string("eval/wikitext_sample.txt")
            .unwrap_or_else(|_| "The tower is 324 metres tall and stands in Paris.".into())
    };
    let tokenizer = load_tokenizer(&dir)?;
    let mut base = Qwen2Model::load(&dir, device.clone())?;
    let baseline = score_text(&mut base, &tokenizer, &text, args.max_tokens)?;

    // Apply the patch into a temp folder that still has config + tokenizer.
    let patch = KwsPatch::read(&args.patch)?;
    let tmp = tempfile_dir()?;
    copy_sidecar(&dir, &tmp)?;
    apply_patch(&dir, &patch, &tmp.join("model.safetensors"))?;
    let mut edited = Qwen2Model::load(&tmp, device.clone())?;
    let patched = score_text(&mut edited, &tokenizer, &text, args.max_tokens)?;

    // Matched random-edit control: zero the same number of random weights.
    let n = patch
        .tensors
        .iter()
        .map(|t| t.indices.len())
        .sum::<usize>()
        .max(1);
    let random = crate::scan::peakweights::random_shortlist(&base, n, 99)?;
    for w in &random {
        base.set_weight(&w.tensor, w.row, w.col, 0.0)?;
    }
    let random_score = score_text(&mut base, &tokenizer, &text, args.max_tokens)?;

    // Token-level rescues vs regressions on the eval text.
    let (rescues, regressions) = rescue_counts(&dir, &tmp, &tokenizer, &text, args.max_tokens)?;
    let rollback = patched.ppl > baseline.ppl && patched.ppl > random_score.ppl;

    let report = CheckReport {
        baseline_ppl: baseline.ppl,
        patched_ppl: patched.ppl,
        random_ppl: random_score.ppl,
        delta_ppl: patched.ppl - baseline.ppl,
        rescues,
        regressions,
        rollback,
        note: "rollback=true means the patch hurt more than a random edit of the same size".into(),
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn rescue_counts(
    base_dir: &std::path::Path,
    edit_dir: &std::path::Path,
    tokenizer: &tokenizers::Tokenizer,
    text: &str,
    max_tokens: usize,
) -> Result<(usize, usize)> {
    use crate::eval::encode;
    use crate::model::CausalLm;
    let ids = encode(tokenizer, text, max_tokens)?;
    let device = select_device(false)?;
    let mut a = Qwen2Model::load(base_dir, device.clone())?;
    let mut b = Qwen2Model::load(edit_dir, device)?;
    let la = a.forward_logits(&ids)?.flatten_all()?.to_vec1::<f32>()?;
    let lb = b.forward_logits(&ids)?.flatten_all()?.to_vec1::<f32>()?;
    let vocab = a.vocab_size();
    let mut rescues = 0;
    let mut regressions = 0;
    for t in 0..ids.len() - 1 {
        let target = ids[t + 1] as usize;
        let pa = argmax(&la[t * vocab..(t + 1) * vocab]);
        let pb = argmax(&lb[t * vocab..(t + 1) * vocab]);
        let a_ok = pa == target;
        let b_ok = pb == target;
        if !a_ok && b_ok {
            rescues += 1;
        }
        if a_ok && !b_ok {
            regressions += 1;
        }
    }
    Ok((rescues, regressions))
}

fn argmax(row: &[f32]) -> usize {
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn tempfile_dir() -> Result<PathBuf> {
    let dir = std::env::temp_dir().join(format!("kalws-check-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

fn copy_sidecar(from: &std::path::Path, to: &std::path::Path) -> Result<()> {
    for name in ["config.json", "tokenizer.json"] {
        std::fs::copy(from.join(name), to.join(name))?;
    }
    Ok(())
}
