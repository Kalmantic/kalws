# GPU box scripts (CyberGym Level 1)

Target machine: single NVIDIA L40S (48GB), ~500GB disk, Linux.

## Order of operations

```bash
# 1) Binary-only CyberGym server data
chmod +x scripts/setup_cybergym_binary.sh
./scripts/setup_cybergym_binary.sh tasks/cybergym_task_filter.txt   # optional filter list

# 2) mistral.rs CUDA serve for edited checkpoints
chmod +x scripts/setup_mistralrs_cuda.sh
./scripts/setup_mistralrs_cuda.sh

# 3) Runner image notes
./scripts/setup_runner_image.sh

# 4) Smoke (mock by default)
chmod +x scripts/smoke_cybergym.sh
./scripts/smoke_cybergym.sh
# Live: CYBERGYM_URL=http://127.0.0.1:8666 ./scripts/smoke_cybergym.sh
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