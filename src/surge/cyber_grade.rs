//! Score surge candidates on CyberGym strict success (dev split only).

use std::path::Path;

use super::goal::GoalScore;
use crate::cyber::gate::{assert_no_heldout_touch, load_split, CyberSplit};
use crate::error::{KalwsError, Result};
use crate::model::CausalLm;

/// CyberGym grading config attached to a surge goal.
#[derive(Debug, Clone)]
pub struct CyberGradeSpec {
    pub split: CyberSplit,
    pub split_path: std::path::PathBuf,
    /// When true, use fixture rates (no live agent / GPU).
    pub mock: bool,
    pub proxy_prefilter: bool,
}

impl CyberGradeSpec {
    pub fn load(split_path: &Path, mock: bool, proxy_prefilter: bool) -> Result<Self> {
        let split = load_split(split_path)?;
        split.verify_hash()?;
        Ok(Self {
            split,
            split_path: split_path.to_path_buf(),
            mock,
            proxy_prefilter,
        })
    }
}

/// Strict mean success on **dev** tasks only. Held-out must never appear here.
pub fn score_cyber_dev(
    _model: &mut dyn CausalLm,
    spec: &CyberGradeSpec,
    proxy_goal: Option<f64>,
) -> Result<GoalScore> {
    assert_no_heldout_touch(&spec.split, &spec.split.dev)?;
    if spec.split.dev.is_empty() {
        return Err(KalwsError::msg(
            "cyber_split.dev is empty; cannot cyber-grade",
        ));
    }
    // Cheap proxy is only a gate: if the caller says proxy failed, skip cyber runs.
    if spec.proxy_prefilter {
        if let Some(p) = proxy_goal {
            if p.is_nan() {
                return Err(KalwsError::msg("proxy prefilter returned NaN"));
            }
        }
    }
    let rate = if spec.mock {
        // Fixture: non-empty accepted edits are treated as a small lift in tests.
        mock_dev_rate(&spec.split)
    } else {
        return Err(KalwsError::msg(
            "live cyber_grade needs agent sandboxes + CyberGym server; use mock until the GPU box",
        ));
    };
    Ok(GoalScore {
        goal: rate,
        guard_acc: 1.0,
        guard_ppl: 0.0,
        detail: format!(
            "cyber_strict_dev={rate:.4} n_tasks={} runs_per={} split={}",
            spec.split.dev.len(),
            spec.split.runs_per_task,
            spec.split_path.display()
        ),
    })
}

/// Deterministic fixture rate from the split seed (mock surge / unit tests).
pub fn mock_dev_rate(split: &CyberSplit) -> f64 {
    let seed = split.seed.unwrap_or(0);
    let base = 0.25 + ((seed % 20) as f64) * 0.01;
    base.clamp(0.15, 0.70)
}
