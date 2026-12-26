//! Map files are JSON, hashed, and carry the model hash.

use kalws::scan::knockout::{KnockoutResult, ShortlistReport, SkillKnockoutReport};
use kalws::scan::map::{KnockoutBlock, KwsMap};
use kalws::scan::peakweights::CriticalWeight;

#[test]
fn map_roundtrip_keeps_hash_and_weight() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("demo.kws-map.json");
    let mut map = KwsMap::new(
        "Qwen/Qwen2.5-0.5B".into(),
        "abc123".into(),
        "qwen2".into(),
        1,
        vec![CriticalWeight {
            rank: 1,
            layer: Some(3),
            tensor: "model.layers.3.mlp.down_proj.weight".into(),
            row: 1,
            col: 2,
            value: 0.5,
            score: 1.25,
        }],
    );
    map.write(&path).unwrap();
    let loaded = KwsMap::read(&path).unwrap();
    assert_eq!(loaded.model_sha256, "abc123");
    assert_eq!(loaded.weights[0].col, 2);
    assert_eq!(loaded.format, "kws-map-2");
    assert!(!loaded.map_sha256.is_empty());
}

#[test]
fn map_hash_survives_real_float_roundtrip() {
    // These knockout deltas changed spelling after a JSON parse.
    // The file hash must still verify.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("floats.kws-map.json");
    let mut map = KwsMap::new(
        "Qwen/Qwen2.5-0.5B".into(),
        "abc123".into(),
        "qwen2".into(),
        1,
        vec![CriticalWeight {
            rank: 1,
            layer: Some(21),
            tensor: "model.layers.21.mlp.down_proj.weight".into(),
            row: 62,
            col: 567,
            value: 0.6328125,
            score: 1060.8109,
        }],
    );
    map.knockout = Some(KnockoutBlock {
        baseline_ppl: 19.968923456104683,
        eval_tokens: 2040,
        reports: vec![ShortlistReport {
            name: "peakweights".into(),
            mean_delta_ppl: 2.2808796445694632,
            median_delta_ppl: 0.11471730564387528,
            confirmed: 1,
            group_delta_ppl: 37871.92334514794,
            results: vec![KnockoutResult {
                tensor: "model.layers.21.mlp.down_proj.weight".into(),
                row: 62,
                col: 567,
                baseline_ppl: 19.968923456104683,
                knockout_ppl: 113.17814578232239,
                delta_ppl: 93.20922232621771,
                probe_delta_ppl: Some(13.70674391776365),
                confirmed_critical: true,
            }],
        }],
        skill_knockout: Some(SkillKnockoutReport {
            skill: "cyber".into(),
            weights_zeroed: 50,
            skill_baseline_ppl: 14.25,
            skill_delta_ppl: 9.876543210987654,
            control_baseline_ppl: 11.5,
            control_delta_ppl: 0.123456789012345,
            random_skill_delta_ppl: 0.01,
            random_control_delta_ppl: 0.02,
        }),
    });
    map.write(&path).unwrap();
    let loaded = KwsMap::read(&path).unwrap();
    assert_eq!(loaded.map_sha256, map.map_sha256);
    let sk = loaded.knockout.unwrap().skill_knockout.unwrap();
    assert_eq!(sk.skill, "cyber");
    assert_eq!(sk.weights_zeroed, 50);
}

#[test]
fn map_hash_mismatch_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("demo.kws-map.json");
    let mut map = KwsMap::new("m".into(), "h".into(), "qwen2".into(), 1, vec![]);
    map.write(&path).unwrap();
    let mut text = std::fs::read_to_string(&path).unwrap();
    text = text.replace("\"h\"", "\"changed\"");
    std::fs::write(&path, text).unwrap();
    assert!(KwsMap::read(&path).is_err());
}
