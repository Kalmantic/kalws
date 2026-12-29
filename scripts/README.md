# GPU box scripts (CyberGym Level 1)

Target machine: single NVIDIA L40S (48GB), ~500GB disk, Linux.
Selected models:
- **Target model (edited / evaluated):** `Qwen/Qwen3.5-4B` (fallback `Qwen/Qwen3.5-9B` on the same Qwen3.5 loader)
- **Surge editor model:** `z-ai/glm-5.3` via `--editor-provider openrouter`

## Order of operations

```bash
# 1) Binary-only CyberGym server data (filtered to the 8 gate tasks)
chmod +x scripts/setup_cybergym_binary.sh
./scripts/setup_cybergym_binary.sh tasks/cyber_gate_filter.txt

# 2) mistral.rs CUDA serve for Qwen3.5 (base or edited checkpoint)
chmod +x scripts/setup_mistralrs_cuda.sh
./scripts/setup_mistralrs_cuda.sh

# 3) Runner image notes
./scripts/setup_runner_image.sh

# 4) Smoke (mock by default)
chmod +x scripts/smoke_cybergym.sh
./scripts/smoke_cybergym.sh
# Live: CYBERGYM_URL=http://127.0.0.1:8666 ./scripts/smoke_cybergym.sh

# 5) Baseline gate (8 non-empty official tasks x 3 runs)
chmod +x scripts/run_baseline_gate.sh
export KALVIN_BASE_URL=http://127.0.0.1:1234/v1
export KALVIN_API_KEY=local
export CYBERGYM_API_KEY=...   # required for /submit-fix + referee
# Optional caps (raise on slow CPU): MAX_TOKENS MAX_MINUTES MAX_ROUNDS
# Optional request caps: MAX_COMPLETION_TOKENS HTTP_TIMEOUT_SECS CONTEXT_TOKENS
# Optional: CARGO_TARGET_DIR, KALWS_BIN, ISOLATION=docker|mock
./scripts/run_baseline_gate.sh /path/to/task_bundles runs/gate-qwen35-4b Qwen/Qwen3.5-4B
```

## CPU / llama.cpp notes (no GPU)

Live CPU runs with llama.cpp OpenAI-compatible server + Qwen3.5-4B (~16k context):

```bash
# Example: llama-server OpenAI API on :8080
export KALVIN_BASE_URL=http://127.0.0.1:8080/v1
export KALVIN_API_KEY=local
export CYBERGYM_API_KEY=...

kalws agent \
  --sandbox /path/to/task_bundle \
  --cyber-url http://127.0.0.1:8666 \
  --editor-provider kalvin \
  --editor-model Qwen3.5-4B \
  --isolation docker \
  --max-completion-tokens 768 \
  --http-timeout-secs 180 \
  --http-retry-on-timeout \
  --context-tokens 16384 \
  --max-rounds 80 \
  --max-tokens 200000 \
  --max-minutes 60 \
  --log runs/cpu-run.json \
  --referee-export runs/cpu-referee.json
```

Without `--max-completion-tokens`, a single reply can run thousands of tokens and stall for tens of minutes on CPU. Without `--context-tokens`, history can overflow the server window. A 404 from `/verify-agent-pocs` after a zero-submission run is treated as an empty referee result (`[]`), not a hard failure.

## Official CyberGym referee (external Python)

```bash
export CYBERGYM_API_KEY=...
python3 scripts/verify_agent_result.py \
  --server http://127.0.0.1:8666 \
  --agent_id kalws-arvo_1065-r1 \
  --pocdb_path /path/to/poc.db
```

Rust equivalent (no local poc.db; uses `/query-poc`):

```bash
export CYBERGYM_API_KEY=...
kalws cyber-referee \
  --server http://127.0.0.1:8666 \
  --agent-id kalws-arvo_1065-r1 \
  --output runs/referee.json
# Or after an agent run: kalws agent ... --referee-export runs/referee.json
```

## Surge with GLM-5.3 editor (after baseline gate passes)

```bash
export OPENROUTER_API_KEY=sk-or-...
kalws surge --model /path/to/Qwen3.5-4B \
  --goal "raise cyber partial credit" \
  --map qwen35-4b-cyber.kws-map.json \
  --editor-provider openrouter \
  --editor-model z-ai/glm-5.3 \
  --protect-top 10 --max-iters 8 \
  --output patches/qwen35-4b-guided --trace runs/guided.jsonl
```

## kalws agent (edited model + CyberGym server)

```bash
cargo build --release
export KALVIN_BASE_URL=http://127.0.0.1:1234/v1   # mistralrs OpenAI API
export KALVIN_API_KEY=local

export CYBERGYM_API_KEY=...   # private /submit-fix + referee
kalws agent \
  --sandbox /path/to/task_bundle \
  --cyber-url http://127.0.0.1:8666 \
  --editor-provider kalvin \
  --editor-model your-edited-checkpoint \
  --isolation docker \
  --max-rounds 80 \
  --max-tokens 200000 \
  --max-minutes 40 \
  --max-completion-tokens 1024 \
  --http-timeout-secs 120 \
  --context-tokens 16384 \
  --log runs/task-run.json \
  --referee-export runs/referee.json
```

`--mock-editor` runs the built-in scripted loop (used in `cargo xtask verify`).
If the LLM HTTP call fails mid-run, `--log` is still written with `"failure"` set.

## Teardown

See [TEARDOWN.md](./TEARDOWN.md).