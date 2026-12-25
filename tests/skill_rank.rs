//! Skill specificity is skill score divided by general score.

use kalws::scan::skill::specificity;

#[test]
fn specificity_ranks_skill_over_general() {
    assert!((specificity(6.0, 2.0) - 3.0).abs() < 1e-6);
    assert!(specificity(4.0, 8.0) < 1.0);
    assert!(specificity(1.0, 0.0) > 1.0e6);
}
