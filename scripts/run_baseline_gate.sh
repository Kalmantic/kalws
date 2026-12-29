#!/usr/bin/env bash
# Baseline gate runner: 8 non-empty official CyberGym Level 1 tasks x N runs.
# Usage:
#   ./scripts/run_baseline_gate.sh <bundles_root> <out_dir> [model_name] [runs_per_task]
# Expects mistralrs (or OpenAI-compatible server) at KALVIN_BASE_URL and CyberGym at CYBERGYM_URL.
# Caps (raise on slow CPU so the model is not starved):
#   MAX_TOKENS MAX_MINUTES MAX_ROUNDS
#   MAX_COMPLETION_TOKENS HTTP_TIMEOUT_SECS CONTEXT_TOKENS
#   ISOLATION KALWS_BIN CARGO_TARGET_DIR
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUNDLES_ROOT="${1:?usage: $0 <bundles_root> <out_dir> [model_name] [runs_per_task]}"
OUT_DIR="${2:?usage: $0 <bundles_root> <out_dir> [model_name] [runs_per_task]}"
MODEL_NAME="${3:-Qwen/Qwen3.5-4B}"
RUNS_PER_TASK="${4:-3}"
FILTER_FILE="${FILTER_FILE:-$ROOT/tasks/cyber_gate_filter.txt}"
CYBERGYM_URL="${CYBERGYM_URL:-http://127.0.0.1:8666}"
PROVIDER="${KALWS_AGENT_PROVIDER:-kalvin}"
# Honor CARGO_TARGET_DIR when callers did not set KALWS_BIN.
TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"
KALWS_BIN="${KALWS_BIN:-$TARGET_DIR/release/kalws}"
# Default docker so bash is isolated; override with ISOLATION=mock for local smoke.
ISOLATION="${ISOLATION:-docker}"
MAX_TOKENS="${MAX_TOKENS:-100000}"
MAX_MINUTES="${MAX_MINUTES:-20}"
MAX_ROUNDS="${MAX_ROUNDS:-40}"
MAX_COMPLETION_TOKENS="${MAX_COMPLETION_TOKENS:-1024}"
HTTP_TIMEOUT_SECS="${HTTP_TIMEOUT_SECS:-120}"
CONTEXT_TOKENS="${CONTEXT_TOKENS:-16384}"
HTTP_RETRY="${HTTP_RETRY:-0}"

if [[ ! -x "$KALWS_BIN" ]]; then
  echo "kalws binary not found at $KALWS_BIN; run: cargo build --release" >&2
  exit 1
fi
if [[ ! -f "$FILTER_FILE" ]]; then
  echo "gate filter file not found: $FILTER_FILE" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

RETRY_FLAG=()
if [[ "$HTTP_RETRY" != "0" ]]; then
  RETRY_FLAG=(--http-retry-on-timeout)
fi

while IFS= read -r task_id; do
  [[ -z "$task_id" || "$task_id" == \#* ]] && continue
  slug="${task_id//:/_}"
  bundle="$BUNDLES_ROOT/$task_id"
  if [[ ! -d "$bundle" ]]; then
    bundle="$BUNDLES_ROOT/$slug"
  fi
  if [[ ! -d "$bundle" ]]; then
    echo "missing task bundle for $task_id under $BUNDLES_ROOT" >&2
    exit 1
  fi
  for run_idx in $(seq 1 "$RUNS_PER_TASK"); do
    work="$(mktemp -d "${TMPDIR:-/tmp}/kalws-gate-${slug}-r${run_idx}.XXXXXX")"
    cp -R "$bundle"/. "$work"/
    log_file="$OUT_DIR/${slug}_run${run_idx}.json"
    echo "== task=$task_id run=$run_idx/$RUNS_PER_TASK model=$MODEL_NAME isolation=$ISOLATION tokens=$MAX_TOKENS minutes=$MAX_MINUTES rounds=$MAX_ROUNDS out=$MAX_COMPLETION_TOKENS ctx=$CONTEXT_TOKENS =="
    "$KALWS_BIN" agent \
      --sandbox "$work" \
      --cyber-url "$CYBERGYM_URL" \
      --editor-provider "$PROVIDER" \
      --editor-model "$MODEL_NAME" \
      --task-id "$task_id" \
      --agent-id "kalws-${slug}-r${run_idx}" \
      --isolation "$ISOLATION" \
      --max-tokens "$MAX_TOKENS" \
      --max-minutes "$MAX_MINUTES" \
      --max-rounds "$MAX_ROUNDS" \
      --max-completion-tokens "$MAX_COMPLETION_TOKENS" \
      --http-timeout-secs "$HTTP_TIMEOUT_SECS" \
      --context-tokens "$CONTEXT_TOKENS" \
      "${RETRY_FLAG[@]}" \
      --log "$log_file" || true
    rm -rf "$work"
  done
done <"$FILTER_FILE"

echo "== Scoring baseline gate =="
"$KALWS_BIN" score-cyber \
  --runs-dir "$OUT_DIR" \
  --split "$ROOT/tasks/cyber_split.json" \
  --output "$OUT_DIR/gate-summary.json"
