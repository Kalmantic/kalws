//! Server-side vector store for rank-one proposals.
//!
//! The editor never sends full U/V vectors. It asks for `mean_input` or
//! `contrast_direction`, gets a short `vector_id`, then passes that id to
//! `propose_rank1`.

use std::collections::HashMap;

use crate::error::{KalwsError, Result};

/// Named vectors computed by surge tools and referenced by `propose_rank1`.
#[derive(Debug, Default)]
pub struct VectorStore {
    next: u64,
    vectors: HashMap<String, Vec<f32>>,
}

impl VectorStore {
    pub fn insert(&mut self, data: Vec<f32>) -> String {
        let id = format!("v{}", self.next);
        self.next += 1;
        self.vectors.insert(id.clone(), data);
        id
    }

    pub fn get(&self, id: &str) -> Result<&[f32]> {
        self.vectors
            .get(id)
            .map(|v| v.as_slice())
            .ok_or_else(|| KalwsError::msg(format!("unknown vector id {id}")))
    }

    pub fn len(&self) -> usize {
        self.vectors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.vectors.is_empty()
    }
}

/// Mean of matching slots across captures. Missing keys are skipped.
pub fn mean_across(captures: &[Vec<f32>]) -> Result<Vec<f32>> {
    let Some(first) = captures.first() else {
        return Err(KalwsError::msg("need at least one activation vector"));
    };
    let n = first.len();
    let mut out = vec![0.0f32; n];
    for cap in captures {
        if cap.len() != n {
            return Err(KalwsError::msg("activation width mismatch"));
        }
        for (i, v) in cap.iter().enumerate() {
            out[i] += *v;
        }
    }
    let scale = 1.0 / captures.len() as f32;
    for v in &mut out {
        *v *= scale;
    }
    Ok(out)
}

/// Element-wise `pos - neg`. Lengths must match.
pub fn contrast(pos: &[f32], neg: &[f32]) -> Result<Vec<f32>> {
    if pos.len() != neg.len() {
        return Err(KalwsError::msg("contrast vector length mismatch"));
    }
    Ok(pos.iter().zip(neg).map(|(a, b)| a - b).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn store_round_trips_ids() {
        let mut store = VectorStore::default();
        let id = store.insert(vec![1.0, 2.0]);
        assert_eq!(store.get(&id).unwrap(), &[1.0, 2.0]);
        assert!(store.get("v999").is_err());
    }

    #[test]
    fn contrast_is_elementwise() {
        let out = contrast(&[3.0, 1.0], &[1.0, 4.0]).unwrap();
        assert_eq!(out, vec![2.0, -3.0]);
    }
}
