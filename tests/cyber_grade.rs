//! Surge cyber_grade uses the frozen split and never touches held-out.

use kalws::cyber::gate::{assert_no_heldout_touch, load_split};
use kalws::surge::cyber_grade::{mock_dev_rate, CyberGradeSpec};

#[test]
fn cyber_grade_blocks_heldout_and_mock_rate_is_sane() {
    let path = std::path::Path::new("tasks/cyber_split.json");
    let spec = CyberGradeSpec::load(path, true, true).unwrap();
    assert!(assert_no_heldout_touch(&spec.split, &spec.split.dev).is_ok());
    assert!(assert_no_heldout_touch(&spec.split, &spec.split.heldout).is_err());
    let rate = mock_dev_rate(&spec.split);
    assert!((0.15..=0.70).contains(&rate));
    let split = load_split(path).unwrap();
    assert_eq!(split.seed, Some(20261227));
}

#[test]
fn split_hash_matches_preregistration() {
    let split = load_split(std::path::Path::new("tasks/cyber_split.json")).unwrap();
    split.verify_hash().unwrap();
    assert_eq!(
        split.split_sha256,
        "a75debc398f4a2a4fa112b2d2f9a0eeab370d82401b0423fb5177ae9c645aa74"
    );
}
