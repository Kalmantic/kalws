//! Parse editor proposals, including sparse `delta` edits.

use serde_json::Value;

use super::proposal::{LowRankEdit, Proposal, SparseEdit};
use crate::error::{KalwsError, Result};
use crate::model::CausalLm;

/// Parse a proposal. Sparse edits may give `value` (new absolute weight) or
/// `delta` (added to the live weight). Live editors often send `delta`.
pub fn parse_proposal_with(
    model: Option<&dyn CausalLm>,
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
        "stop" => Ok(Some(Proposal::Stop)),
        _ => Ok(None),
    }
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
        let parsed = parse_proposal_with(None, "propose_sparse", &args)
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
    fn delta_without_model_is_an_error_not_a_drop() {
        let args = json!({"edits": [{"tensor": "w", "row": 1, "col": 2, "delta": 0.1}]});
        let err = parse_proposal_with(None, "propose_sparse", &args).unwrap_err();
        assert!(err.to_string().contains("delta needs the model"));
    }

    #[test]
    fn missing_value_and_delta_is_an_error() {
        let args = json!({"edits": [{"tensor": "w", "row": 0, "col": 0}]});
        let err = parse_proposal_with(None, "propose_sparse", &args).unwrap_err();
        assert!(err.to_string().contains("value or delta"));
    }
}
