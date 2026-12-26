//! Versioned, hashed JSON map written by `kalws scan`.

use serde::{Deserialize, Serialize};

use super::knockout::{ShortlistReport, SkillKnockoutReport};
use super::peakweights::CriticalWeight;
use super::skill::SkillWeight;
use crate::error::Result;
use crate::hash::sha256_bytes;

/// On-disk map tied to the base model hash.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KwsMap {
    pub format: String,
    pub tool: String,
    pub model_id: String,
    pub model_sha256: String,
    pub architecture: String,
    pub top_k: usize,
    pub scoring: String,
    pub dummy_input: String,
    #[serde(default)]
    pub skill: Option<String>,
    pub weights: Vec<CriticalWeight>,
    /// Skill-probe PeakWeights, ranked by raw skill score.
    #[serde(default)]
    pub skill_peak: Vec<CriticalWeight>,
    /// Same candidates ranked by skill_score / general_score.
    #[serde(default)]
    pub skill_weights: Vec<SkillWeight>,
    #[serde(default)]
    pub knockout: Option<KnockoutBlock>,
    /// SHA-256 of the canonical JSON with this field empty.
    #[serde(default)]
    pub map_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnockoutBlock {
    pub baseline_ppl: f64,
    pub eval_tokens: usize,
    pub reports: Vec<ShortlistReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skill_knockout: Option<SkillKnockoutReport>,
}

impl KwsMap {
    pub fn new(
        model_id: String,
        model_sha256: String,
        architecture: String,
        top_k: usize,
        weights: Vec<CriticalWeight>,
    ) -> Self {
        Self {
            format: "kws-map-2".into(),
            tool: "kalws".into(),
            model_id,
            model_sha256,
            architecture,
            top_k,
            scoring: "peakweights: |weight| * |max_activation|".into(),
            dummy_input: crate::eval::peakweights_dummy_text(),
            skill: None,
            weights,
            skill_peak: Vec::new(),
            skill_weights: Vec::new(),
            knockout: None,
            map_sha256: String::new(),
        }
    }

    /// Hash the pretty JSON body with an empty hash field.
    /// Pretty text is hashed as written, because f64 knockout values do not
    /// always reprint the same way after a JSON parse.
    pub fn compute_hash(&self) -> Result<String> {
        let mut clone = self.clone();
        clone.map_sha256.clear();
        let text = serde_json::to_string_pretty(&clone)?;
        Ok(sha256_bytes(text.as_bytes()))
    }

    pub fn write(&mut self, path: &std::path::Path) -> Result<()> {
        self.map_sha256 = self.compute_hash()?;
        let text = serde_json::to_string_pretty(self)?;
        std::fs::write(path, text)?;
        Ok(())
    }

    pub fn read(path: &std::path::Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let map: Self = serde_json::from_str(&text)?;
        if !map.map_sha256.is_empty() {
            // Verify the bytes on disk. Do not re-serialize parsed floats.
            let needle = format!("\"map_sha256\": \"{}\"", map.map_sha256);
            let body = text.replace(&needle, "\"map_sha256\": \"\"");
            let expect = sha256_bytes(body.as_bytes());
            if expect != map.map_sha256 {
                return Err(crate::error::KalwsError::msg("map sha256 mismatch"));
            }
        }
        Ok(map)
    }
}
