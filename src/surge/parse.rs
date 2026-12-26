//! Parse editor proposals, including sparse `delta` and rank-one vector ids.

use serde_json::Value;

use super::proposal::{LowRankEdit, Proposal, Rank1Edit, SparseEdit};
use super::vectors::VectorStore;
use crate::error::{KalwsError, Result};
use crate::model::CausalLm;

/// Parse a proposal. Sparse edits may give `value` or `delta`.
/// Rank-one edits resolve `u_id` / `v_id` through the vector store.
pub fn parse_proposal_with(
    model: Option<&dyn CausalLm>,
    vectors: Option<&VectorStore>,
    name: &str,
    args: &Value,
) -> Result<Option<Proposal>> {
    match name {
        "propose_sparse" => Ok(Some(Proposal::Sparse {
            edits: parse_sparse(model, args)?,
        })),
        "propose_lowrank" => {
            let edit: LowRankEdit = serde_json::from_value(args.clone())
                .map_err(|e| KalwsError::msg(format!("bad low-rank proposal: {e}")))?;
            Ok(Some(Proposal::LowRank { edit }))
        }
        "propose_rank1" => Ok(Some(Proposal::Rank1 {
            edits: parse_rank1(vectors, args)?,
        })),
        "stop" => Ok(Some(Proposal::Stop)),
        _ => Ok(None),
    }
}

fn parse_rank1(vectors: Option<&VectorStore>, args: &Value) -> Result<Vec<Rank1Edit>> {
    let store = vectors.ok_or_else(|| KalwsError::msg("propose_rank1 needs the vector store"))?;
    let items = args["edits"]
        .as_array()
        .ok_or_else(|| KalwsError::msg("propose_rank1 needs a non-empty edits array"))?;
    if items.is_empty() {
        return Err(KalwsError::msg(
            "propose_rank1 needs a non-empty edits array",
        ));
    }
    let mut edits = Vec::new();
    for it in items {
        let tensor = it["tensor"]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| KalwsError::msg(format!("rank1 edit needs tensor: {it}")))?
            .to_string();
        let u_id = it["u_id"]
            .as_str()
            .ok_or_else(|| KalwsError::msg(format!("rank1 edit needs u_id: {it}")))?;
        let v_id = it["v_id"]
            .as_str()
            .ok_or_else(|| KalwsError::msg(format!("rank1 edit needs v_id: {it}")))?;
        let scale = json_f64(&it["scale"]).ok_or_else(|| {
            KalwsError::msg(format!("rank1 edit needs numeric scale: {it}"))
        })? as f32;
        edits.push(Rank1Edit {
            tensor,
            scale,
            u: store.get(u_id)?.to_vec(),
            v: store.get(v_id)?.to_vec(),
        });
    }
    Ok(edits)
}

fn parse_sparse(model: Option<&dyn CausalLm>, args: &Value) -> Result<Vec<SparseEdit>> {
    let items = args["edits"]
        .as_array()
        .ok_or_else(|| KalwsError::msg("propose_sparse needs a non-empty edits array"))?;
    if items.is_empty() {
        return Err(KalwsError::msg(
            "propose_sparse needs a non-empty edits array",
        ));
    }
    let mut edits = Vec::new();
    for it in items {
        edits.push(parse_one(model, it)?);
    }
    Ok(edits)
}

fn parse_one(model: Option<&dyn CausalLm>, it: &Value) -> Result<SparseEdit> {
    let tensor = it["tensor"]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| KalwsError::msg(format!("sparse edit needs tensor: {it}")))?
        .to_string();
    let row = req_index(it, "row")?;
    let col = req_index(it, "col")?;
    // Prefer an absolute value when both fields are present.
    let value = if let Some(v) = json_f64(&it["value"]).or_else(|| json_f64(&it["new_value"])) {
        v as f32
    } else if let Some(d) = json_f64(&it["delta"]) {
        let m = model.ok_or_else(|| KalwsError::msg("delta needs the model"))?;
        m.get_weight(&tensor, row, col)? + d as f32
    } else {
        return Err(KalwsError::msg(format!(
            "sparse edit needs value or delta: {it}"
        )));
    };
    Ok(SparseEdit {
        tensor,
        row,
        col,
        value,
    })
}

fn req_index(it: &Value, key: &str) -> Result<usize> {
    it[key]
        .as_u64()
        .map(|n| n as usize)
        .ok_or_else(|| KalwsError::msg(format!("sparse edit needs integer {key}: {it}")))
}

fn json_f64(v: &Value) -> Option<f64> {
    v.as_f64().or_else(|| v.as_i64().map(|n| n as f64))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn value_edit_parses_without_a_model() {
        let args = json!({"edits": [{"tensor": "w", "row": 1, "col": 2, "value": 0.5}]});
        let parsed = parse_proposal_with(None, None, "propose_sparse", &args)
            .unwrap()
            .unwrap();
        match parsed {
            Proposal::Sparse { edits } => {
                assert_eq!(edits[0].tensor, "w");
                assert_eq!(edits[0].value, 0.5);
            }
            _ => panic!("expected sparse"),
        }
    }

    #[test]
    fn rank1_resolves_vector_ids() {
        let mut store = VectorStore::default();
        let u = store.insert(vec![1.0, 0.0]);
        let v = store.insert(vec![0.0, 1.0, 0.0]);
        let args = json!({"edits": [{
            "tensor": "w",
            "u_id": u,
            "v_id": v,
            "scale": -0.01
        }]});
        let parsed = parse_proposal_with(None, Some(&store), "propose_rank1", &args)
            .unwrap()
            .unwrap();
        match parsed {
            Proposal::Rank1 { edits } => {
                assert_eq!(edits[0].u, vec![1.0, 0.0]);
                assert_eq!(edits[0].v, vec![0.0, 1.0, 0.0]);
                assert_eq!(edits[0].scale, -0.01);
            }
            _ => panic!("expected rank1"),
        }
    }

    #[test]
    fn delta_without_model_is_an_error_not_a_drop() {
        let args = json!({"edits": [{"tensor": "w", "row": 1, "col": 2, "delta": 0.1}]});
        let err = parse_proposal_with(None, None, "propose_sparse", &args).unwrap_err();
        assert!(err.to_string().contains("delta needs the model"));
    }

    #[test]
    fn missing_value_and_delta_is_an_error() {
        let args = json!({"edits": [{"tensor": "w", "row": 0, "col": 0}]});
        let err = parse_proposal_with(None, None, "propose_sparse", &args).unwrap_err();
        assert!(err.to_string().contains("value or delta"));
    }
}
