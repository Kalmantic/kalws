//! `kalws scan`: find critical weights, optionally knock them out.

pub mod agent;
mod agent_tools;
pub mod knockout;
mod knockout_ops;
pub mod map;
mod peak_heap;
pub mod peakweights;
mod shortlist;
pub mod skill;

use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::error::Result;
use crate::eval::{load_tokenizer, read_lines};
use crate::hash::sha256_model_dir;
use crate::hub::resolve_model;
use crate::model::{load_causal_lm, select_device, CausalLm};

/// Arguments for the scan subcommand.
pub struct ScanArgs {
    pub model: String,
    pub top_k: usize,
    pub output: Option<PathBuf>,
    pub eval_text: Option<PathBuf>,
    pub probe: Option<PathBuf>,
    pub control_probe: Option<PathBuf>,
    pub skill: Option<String>,
    pub knockout: bool,
    pub agent: bool,
    pub dry_run: bool,
    pub editor_model: String,
    pub editor_provider: String,
    pub max_tokens: usize,
    pub metal: bool,
}

/// Run scan end to end and write a hashed `.kws-map.json`.
pub fn run_scan(args: ScanArgs) -> Result<PathBuf> {
    let started = Instant::now();
    let dir = resolve_model(&args.model)?;
    let device = select_device(args.metal)?;
    eprintln!("loading {} on {:?}", dir.display(), device);
    let mut model = load_causal_lm(&dir, device)?;
    let model_hash = sha256_model_dir(&dir)?;

    eprintln!("PeakWeights scoring (top-{})", args.top_k);
    let (peak, _capture) = peakweights::find_peak_weights(&mut model, &dir, args.top_k, &[])?;
    for w in peak.iter().take(10) {
        crate::out::line(format!(
            "#{:<3} score={:.4}  {}[{}, {}]  value={:.6}",
            w.rank, w.score, w.tensor, w.row, w.col, w.value
        ));
    }
    let arch = if crate::model::is_qwen35_config(&dir)? { "qwen3_5" } else { "qwen2" };
    let mut map = map::KwsMap::new(args.model.clone(), model_hash, arch.into(), args.top_k, peak.clone());

    if let Some(skill) = &args.skill {
        eprintln!("skill scan: {skill}");
        let (sw, sp) = skill::rank_skill_weights(
            &mut model, &dir, skill, args.probe.as_deref(), args.control_probe.as_deref(), args.top_k,
        )?;
        crate::out::line("skill PeakWeights (raw skill score):");
        for w in sp.iter().take(5) {
            crate::out::line(format!("  #{:<3} score={:.4}  {}[{}, {}]", w.rank, w.score, w.tensor, w.row, w.col));
        }
        crate::out::line("skill specificity (skill score / control score):");
        for w in sw.iter().take(5) {
            crate::out::line(format!(
                "  #{:<3} spec={:.4}  {}[{}, {}]  skill={:.4} control={:.4}",
                w.rank, w.specificity, w.tensor, w.row, w.col, w.skill_score, w.general_score
            ));
        }
        map.skill = Some(skill.clone());
        map.skill_peak = sp;
        map.skill_weights = sw;
    }

    if args.knockout {
        map.knockout = Some(run_knockout_stage(&mut model, &dir, &args, &peak, &map.skill_weights)?);
    }

    if args.agent {
        let eval_text = load_eval_text(args.eval_text.as_deref())?;
        let probes = load_scan_probes(args.probe.as_deref(), args.skill.as_deref())?
            .unwrap_or_else(|| read_lines(Path::new("probes/code.txt")).unwrap_or_default());
        let agent_out = agent::run_agent(&mut model, agent::AgentRun {
            model_dir: &dir,
            peak: &peak,
            eval_text: &eval_text,
            probes: &probes,
            editor_model: &args.editor_model,
            editor_provider: &args.editor_provider,
            dry_run: args.dry_run,
        })?;
        crate::out::line(serde_json::to_string_pretty(&agent_out)?);
    }

    let out = args.output.unwrap_or_else(|| {
        PathBuf::from(format!("{}.kws-map.json", args.model.replace('/', "--")))
    });
    map.write(&out)?;
    eprintln!("wrote {} sha256={} in {:.1}s", out.display(), map.map_sha256, started.elapsed().as_secs_f64());
    Ok(out)
}

fn run_knockout_stage(
    model: &mut Box<dyn CausalLm>,
    dir: &Path,
    args: &ScanArgs,
    peak: &[peakweights::CriticalWeight],
    skill_weights: &[skill::SkillWeight],
) -> Result<map::KnockoutBlock> {
    eprintln!("knockout comparison: PeakWeights vs magnitude vs random");
    let eval_text = load_eval_text(args.eval_text.as_deref())?;
    let probes = load_scan_probes(args.probe.as_deref(), args.skill.as_deref())?;
    let tokenizer = load_tokenizer(dir)?;
    let magnitude = peakweights::magnitude_shortlist(model, args.top_k)?;
    let random = peakweights::random_shortlist(model, args.top_k, 7)?;
    let (baseline, reports) = knockout::compare_shortlists(model, &knockout::CompareArgs {
        tokenizer: &tokenizer, eval_text: &eval_text, probes: probes.as_deref(),
        max_tokens: args.max_tokens, peak, magnitude: &magnitude, random: &random,
    })?;
    crate::out::line(format!("baseline ppl={:.4} on {} tokens", baseline.ppl, baseline.tokens));
    for r in &reports {
        let max_d = r.results.iter().map(|x| x.delta_ppl).fold(f64::NEG_INFINITY, f64::max);
        crate::out::line(format!(
            "{:<12} mean_delta_ppl={:.4}  median={:.4}  max={:.4}  confirmed={}  group_delta={:.4}",
            r.name, r.mean_delta_ppl, r.median_delta_ppl, max_d, r.confirmed, r.group_delta_ppl
        ));
    }
    if let Some(top) = peak.first() {
        let delta = knockout::knockout_neuron(model, &tokenizer, &eval_text, args.max_tokens, &top.tensor, top.row, &baseline)?;
        crate::out::line(format!("neuron knockout {} row {} delta_ppl={:.4}", top.tensor, top.row, delta));
    }
    let skill_knockout = match (args.skill.as_deref(), probes.as_deref()) {
        (Some(skill), Some(skill_probes)) if !skill_weights.is_empty() => {
            let ctrl = skill::resolve_control_probes(skill, args.control_probe.as_deref())?;
            let list = knockout::skill_weights_to_critical(skill_weights);
            let rnd = peakweights::random_shortlist(model, list.len(), 19)?;
            let rep = knockout::skill_group_knockout(model, &knockout::SkillGroupArgs {
                skill, tokenizer: &tokenizer, skill_probes, control_probes: &ctrl,
                max_tokens: args.max_tokens, skill_shortlist: &list, random_shortlist: &rnd,
            })?;
            crate::out::line(format!(
                "skill_group  skill={} n={} skill_delta={:.4} control_delta={:.4} rnd_skill={:.4} rnd_control={:.4}",
                rep.skill, rep.weights_zeroed, rep.skill_delta_ppl, rep.control_delta_ppl,
                rep.random_skill_delta_ppl, rep.random_control_delta_ppl
            ));
            Some(rep)
        }
        _ => None,
    };
    Ok(map::KnockoutBlock { baseline_ppl: baseline.ppl, eval_tokens: baseline.tokens, reports, skill_knockout })
}

fn load_scan_probes(probe: Option<&Path>, skill: Option<&str>) -> Result<Option<Vec<String>>> {
    if let Some(path) = probe {
        return Ok(Some(read_lines(path)?));
    }
    if let Some(skill) = skill {
        let path = skill::skill_probe_path(skill, None);
        if path.exists() {
            return Ok(Some(read_lines(&path)?));
        }
    }
    Ok(None)
}

fn load_eval_text(path: Option<&Path>) -> Result<String> {
    if let Some(path) = path {
        return Ok(std::fs::read_to_string(path)?);
    }
    for candidate in ["eval/smoke/neutral/pride_dev.txt", "eval/smoke/wikitext_sample.txt"] {
        if Path::new(candidate).exists() {
            return Ok(std::fs::read_to_string(candidate)?);
        }
    }
    Ok("The tower is 324 metres tall and stands in Paris.".into())
}
