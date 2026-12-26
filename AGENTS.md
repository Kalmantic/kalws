# AGENTS.md

Same conventions as `CLAUDE.md`. Read that file before changing kalws.

## Required loop

1. Read `PLAN.md` and pick the next open item.
2. Change the smallest set of files that can close it.
3. Add or update a test for the change.
4. Run the real command on Qwen2.5-0.5B, or the mock editor if no provider key is set.
5. Inspect the output. Do not mark the item done from a compile alone.
6. Run `cargo xtask verify` before every push.

## Commands

```bash
cargo build --release
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo xtask verify
```

## Do not

- Add Python tooling
- Invent KalGateway or Kalvin chat endpoints
- Commit checkpoints or generated maps and patches
- Report benchmark numbers that were not measured in the current run
- Drop sparse `delta` edits, hide the protect set from the editor, or treat an empty patch as accept
- Use `cargo clippy --all-features` on Linux
