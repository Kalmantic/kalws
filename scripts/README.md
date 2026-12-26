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
./scripts/run_baseline_gate.sh /path/to/task_bundles runs/gate-qwen35-4b Qwen/Qwen3.5-4B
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

kalws agent \
  --sandbox /path/to/task_bundle \
  --cyber-url http://127.0.0.1:8666 \
  --editor-provider kalvin \
  --editor-model your-edited-checkpoint \
  --log runs/task-run.json
```

`--mock-editor` runs the built-in scripted loop (used in `cargo xtask verify`).

## Teardown

See [TEARDOWN.md](./TEARDOWN.md).