//! JSON map file written by `kalws scan`.

use serde::{Deserialize, Serialize};

use super::knockout::ShortlistReport;
use super::peakweights::CriticalWeight;
use crate::error::Result;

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
    pub weights: Vec<CriticalWeight>,
    pub knockout: Option<KnockoutBlock>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnockoutBlock {
    pub baseline_ppl: f64,
    pub eval_tokens: usize,
    pub reports: Vec<ShortlistReport>,
}

impl KwsMap {
    pub fn new(
        model_id: String,
        model_sha256: String,
        top_k: usize,
        weights: Vec<CriticalWeight>,
    ) -> Self {
        Self {
            format: "kws-map-1".into(),
            tool: "kalws".into(),
            model_id,
            model_sha256,
            architecture: "qwen2".into(),
            top_k,
            scoring: "peakweights: |weight| * |max_activation|".into(),
            dummy_input: crate::eval::peakweights_dummy_text(),
            weights,
            knockout: None,
        }
    }

    pub fn write(&self, path: &std::path::Path) -> Result<()> {
        let text = serde_json::to_string_pretty(self)?;
        std::fs::write(path, text)?;
        Ok(())
    }

    pub fn read(path: &std::path::Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        Ok(serde_json::from_str(&text)?)
    }
}
