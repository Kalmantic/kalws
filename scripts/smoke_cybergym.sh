#!/usr/bin/env bash
# Quick smoke: mock server via kalws tests, or live server if CYBERGYM_URL is set.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "== unit tests (mock server) =="
cargo test --offline cyber_score agent_mock -- --nocapture

if [[ -n "${CYBERGYM_URL:-}" ]]; then
  echo "== live agent dry path against $CYBERGYM_URL =="
  WORK="${TMPDIR:-/tmp}/kalws-cyber-smoke"
  mkdir -p "$WORK"
  echo "smoke task" >"$WORK/description.txt"
  cargo run --release --offline -- agent \
    --sandbox "$WORK" \
    --cyber-url "$CYBERGYM_URL" \
    --task-id "arvo:smoke" \
    --agent-id "kalws-smoke" \
    --mock-editor \
    --log "$WORK/run.json" || true
else
  echo "Set CYBERGYM_URL to hit a real binary-only server (skipped)."
fi

echo "smoke_cybergym ok"