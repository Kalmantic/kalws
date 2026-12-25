//! Command output. MCP mode sends human text to stderr so stdout stays JSON-RPC.

use std::sync::atomic::{AtomicBool, Ordering};

static QUIET: AtomicBool = AtomicBool::new(false);

/// When true, `line` writes to stderr. Used by `kalws mcp`.
pub fn set_quiet(quiet: bool) {
    QUIET.store(quiet, Ordering::SeqCst);
}

pub fn quiet() -> bool {
    QUIET.load(Ordering::SeqCst)
}

/// Print one human-readable line.
pub fn line(msg: impl AsRef<str>) {
    if quiet() {
        eprintln!("{}", msg.as_ref());
    } else {
        println!("{}", msg.as_ref());
    }
}
