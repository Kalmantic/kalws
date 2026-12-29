//! Bash isolation parsing (pipe draining stays in isolate unit tests).

use kalws::agent::Isolation;

#[test]
fn mock_isolation_parses() {
    assert_eq!(Isolation::parse("mock").unwrap(), Isolation::Mock);
    assert_eq!(Isolation::parse("docker").unwrap(), Isolation::Docker);
    assert!(Isolation::parse("nope").is_err());
}
