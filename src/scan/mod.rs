//! `kalws scan`: find critical weights, optionally knock them out.

pub mod agent;
mod agent_tools;
pub mod knockout;
mod knockout_ops;
pub mod map;
pub mod peakweights;
mod shortlist;

use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::error::Result;
use crate::eval::{load_tokenizer, read_lines};
use crate::hash::sha256_model_dir;
use crate::hub::resolve_model;
use crate::model::qwen2::Qwen2Model;
use crate::model::{select_device, CausalLm};

/// Arguments for the scan subcommand.
pub struct ScanArgs {
    pub model: String,
    pub top_k: usize,
    pub output: Option<PathBuf>,
    pub eval_text: Option<PathBuf>,
    pub probe: Option<PathBuf>,
    pub knockout: bool,
    pub agent: bool,
    pub dry_run: bool,
    pub agent_model: String,
    pub max_tokens: usize,
    pub metal: bool,
}

/// Run scan end to end and write a `.kws-map.json`.
pub fn run_scan(args: ScanArgs) -> Result<PathBuf> {
    let started = Instant::now();
    let dir = resolve_model(&args.model)?;
    let device = select_device(args.metal)?;
    eprintln!("loading {} on {:?}", dir.display(), device);
    let mut model = Qwen2Model::load(&dir, device)?;
    let model_hash = sha256_model_dir(&dir)?;

    eprintln!("PeakWeights scoring (top-{})", args.top_k);
    let (peak, _capture) = peakweights::find_peak_weights(&mut model, &dir, args.top_k, &[])?;
    for w in peak.iter().take(10) {
        println!(
            "#{:<3} score={:.4}  {}[{}, {}]  value={:.6}",
            w.rank, w.score, w.tensor, w.row, w.col, w.value
        );
    }

    let mut map = map::KwsMap::new(args.model.clone(), model_hash, args.top_k, peak.clone());

    if args.knockout {
        eprintln!("knockout comparison: PeakWeights vs magnitude vs random");
        let eval_text = load_eval_text(args.eval_text.as_deref())?;
        let probes = if let Some(path) = &args.probe {
            Some(read_lines(path)?)
        } else {
            None
        };
        let tokenizer = load_tokenizer(&dir)?;
        let magnitude = peakweights::magnitude_shortlist(&model, args.top_k)?;
        let random = peakweights::random_shortlist(&model, args.top_k, 7)?;
        let (baseline, reports) = knockout::compare_shortlists(
            &mut model,
            &knockout::CompareArgs {
                tokenizer: &tokenizer,
                eval_text: &eval_text,
                probes: probes.as_deref(),
                max_tokens: args.max_tokens,
                peak: &peak,
                magnitude: &magnitude,
                random: &random,
            },
        )?;
        println!(
            "baseline ppl={:.4} on {} tokens",
            baseline.ppl, baseline.tokens
        );
        for r in &reports {
            let max_delta = r
                .results
                .iter()
                .map(|x| x.delta_ppl)
                .fold(f64::NEG_INFINITY, f64::max);
            println!(
                "{:<12} mean_delta_ppl={:.4}  median={:.4}  max={:.4}  confirmed={}  group_delta={:.4}",
                r.name, r.mean_delta_ppl, r.median_delta_ppl, max_delta, r.confirmed, r.group_delta_ppl
            );
        }
        // Neuron check: zero the row that holds the top PeakWeight, then restore.
        if let Some(top) = peak.first() {
            let delta = knockout::knockout_neuron(
                &mut model,
                &tokenizer,
                &eval_text,
                args.max_tokens,
                &top.tensor,
                top.row,
                &baseline,
            )?;
            println!(
                "neuron knockout {} row {} delta_ppl={:.4}",
                top.tensor, top.row, delta
            );
        }
        map.knockout = Some(map::KnockoutBlock {
            baseline_ppl: baseline.ppl,
            eval_tokens: baseline.tokens,
            reports,
        });
    }

    if args.agent {
        let eval_text = load_eval_text(args.eval_text.as_deref())?;
        let probes = if let Some(path) = &args.probe {
            read_lines(path)?
        } else {
            read_lines(Path::new("probes/code.txt")).unwrap_or_default()
        };
        let agent_out = agent::run_agent(
            &mut model,
            &dir,
            &peak,
            &eval_text,
            &probes,
            &args.agent_model,
            args.dry_run,
        )?;
        println!("{}", serde_json::to_string_pretty(&agent_out)?);
    }

    let out = args.output.unwrap_or_else(|| {
        PathBuf::from(format!("{}.kws-map.json", args.model.replace('/', "--")))
    });
    map.write(&out)?;
    eprintln!(
        "wrote {} in {:.1}s",
        out.display(),
        started.elapsed().as_secs_f64()
    );
    Ok(out)
}

fn load_eval_text(path: Option<&Path>) -> Result<String> {
    if let Some(path) = path {
        return Ok(std::fs::read_to_string(path)?);
    }
    let bundled = Path::new("eval/wikitext_sample.txt");
    if bundled.exists() {
        return Ok(std::fs::read_to_string(bundled)?);
    }
    Ok("The tower is 324 metres tall and stands in Paris. Visitors climb to the first and second levels.".into())
}

// Keep CausalLm in scope for the trait methods used above.
#[allow(dead_code)]
fn _uses_trait(m: &dyn CausalLm) -> usize {
    m.vocab_size()
}
