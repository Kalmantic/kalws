//! Skill specificity and control-probe resolution tests.

use std::path::Path;

use kalws::scan::skill::{resolve_control_probes, specificity};

#[test]
fn specificity_ranks_skill_over_general() {
    assert!((specificity(6.0, 2.0) - 3.0).abs() < 1e-6);
    assert!(specificity(4.0, 8.0) < 1.0);
    assert!(specificity(1.0, 0.0) > 1.0e6);
}

#[test]
fn cyber_defaults_control_probe_to_code_probes() {
    let cyber_ctrl = resolve_control_probes("cyber", None).unwrap();
    let code_lines = kalws::eval::read_lines(Path::new("probes/code.txt")).unwrap();
    assert_eq!(cyber_ctrl, code_lines);
}

#[test]
fn explicit_control_probe_overrides_default_and_errors_when_missing() {
    let dir = tempfile::tempdir().unwrap();
    let custom = dir.path().join("ctrl.txt");
    std::fs::write(&custom, "int main() { return 0; }\n").unwrap();
    let got = resolve_control_probes("math", Some(&custom)).unwrap();
    assert_eq!(got, vec!["int main() { return 0; }"]);

    let missing = dir.path().join("does-not-exist.txt");
    assert!(resolve_control_probes("cyber", Some(&missing)).is_err());
}
