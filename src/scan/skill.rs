//! Skill-specific PeakWeights: skill activations versus general text.

use serde::{Deserialize, Serialize};

use super::peakweights::{
    capture_prompts, rank_from_capture, score_weight, CriticalWeight,
};
use crate::error::{KalwsError, Result};
use crate::eval::{default_generic_prompts, read_lines};
use crate::model::CausalLm;

/// One weight ranked by skill specificity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillWeight {
    pub rank: usize,
    pub tensor: String,
    pub row: usize,
    pub col: usize,
    pub value: f32,
    pub general_score: f32,
    pub skill_score: f32,
    /// skill_score / general_score. Higher means more skill-specific.
    pub specificity: f32,
}

/// Resolve `--skill` to a probe file.
pub fn skill_probe_path(skill: &str, probe: Option<&std::path::Path>) -> std::path::PathBuf {
    if let Some(path) = probe {
        return path.to_path_buf();
    }
    std::path::PathBuf::from(format!("probes/{skill}.txt"))
}

/// Resolve control prompts: explicit `--control-probe`, `probes/code.txt` for cyber, else generic.
pub fn resolve_control_probes(
    skill: &str,
    control_probe: Option<&std::path::Path>,
) -> Result<Vec<String>> {
    if let Some(path) = control_probe {
        if !path.exists() {
            return Err(KalwsError::msg(format!(
                "control probe file not found: {}",
                path.display()
            )));
        }
        return read_lines(path);
    }
    if skill == "cyber" {
        let code = std::path::Path::new("probes/code.txt");
        if code.exists() {
            return read_lines(code);
        }
    }
    Ok(default_generic_prompts())
}

/// Score PeakWeights on skill probes and rank by skill_score / control_score.
pub fn rank_skill_weights(
    model: &mut dyn CausalLm,
    model_dir: &std::path::Path,
    skill: &str,
    probe: Option<&std::path::Path>,
    control_probe: Option<&std::path::Path>,
    top_k: usize,
) -> Result<(Vec<SkillWeight>, Vec<CriticalWeight>)> {
    let path = skill_probe_path(skill, probe);
    if !path.exists() {
        return Err(KalwsError::msg(format!(
            "skill probe file not found: {}",
            path.display()
        )));
    }
    let probes = read_lines(&path)?;
    let control = resolve_control_probes(skill, control_probe)?;
    let general = capture_prompts(model, model_dir, &control, 64)?;
    let skill_cap = capture_prompts(model, model_dir, &probes, 64)?;
    let skill_top = rank_from_capture(model, &skill_cap, top_k)?;

    let mut ranked = Vec::new();
    for w in &skill_top {
        let general_score = score_weight(model, &general, &w.tensor, w.row, w.col)?;
        let skill_score = score_weight(model, &skill_cap, &w.tensor, w.row, w.col)?;
        let specificity = skill_score / general_score.max(1e-8);
        ranked.push(SkillWeight {
            rank: 0,
            tensor: w.tensor.clone(),
            row: w.row,
            col: w.col,
            value: w.value,
            general_score,
            skill_score,
            specificity,
        });
    }
    ranked.sort_by(|a, b| {
        b.specificity
            .partial_cmp(&a.specificity)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for (i, w) in ranked.iter_mut().enumerate() {
        w.rank = i + 1;
    }
    ranked.truncate(top_k);
    Ok((ranked, skill_top))
}

/// Specificity used by tests: skill score divided by general score.
pub fn specificity(skill_score: f32, general_score: f32) -> f32 {
    skill_score / general_score.max(1e-8)
}
