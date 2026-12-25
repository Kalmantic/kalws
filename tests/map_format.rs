//! Map files are JSON and carry the model hash.

use kalws::scan::map::KwsMap;
use kalws::scan::peakweights::CriticalWeight;

#[test]
fn map_roundtrip_keeps_hash_and_weight() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("demo.kws-map.json");
    let map = KwsMap::new(
        "Qwen/Qwen2.5-0.5B".into(),
        "abc123".into(),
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
    assert_eq!(loaded.format, "kws-map-1");
}
