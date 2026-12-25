//! PeakWeights formula: score = |weight| × |max activation|.

use kalws::scan::peakweights::peak_score;

#[test]
fn score_is_abs_weight_times_abs_activation() {
    assert!((peak_score(-2.0, 3.0) - 6.0).abs() < 1e-6);
    assert!((peak_score(2.0, -3.0) - 6.0).abs() < 1e-6);
    assert_eq!(peak_score(0.0, 9.0), 0.0);
}
