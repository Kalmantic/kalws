# CLAUDE.md

Conventions for agents working on kalws.

## What this repo is

Pure Rust CLI. Scan finds PeakWeights. Surge edits them. Check verifies the edit.
Target domain is CyberGym Level 1 (not math). No Python in the tool; a Python
test-only script under `xtask/` for logits, and CyberGym's own Python server as
the external referee, are allowed.

## Commands

```bash
cargo build --release
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo xtask verify
```

`cargo xtask verify` builds release, runs clippy with `-D warnings`, runs all tests, then a fast Qwen2.5-0.5B smoke:
scan -> surge mock editor -> check -> apply/revert with a bit-exact hash check, MCP initialize/tools/list,
and a mock CyberGym agent path (mock server + `kalws agent --mock-editor`).

## CyberGym agent

- `kalws agent` tools: `read`, `bash`, `write`, `edit`, `submit`.
- `submit` POSTs public `/submit-vul` then private `/submit-fix` when `CYBERGYM_API_KEY` is set (real CyberGym shape: each returns `{task_id,exit_code,output,poc_id}` only).
- Missing fix result is `fix_missing` (e.g. `no_api_key`), **not** treated as a fix crash. Strict success needs `fix_exit_code == Some(0)`.
- Sandbox dir needs `description.txt`; optional `repo-vul.tar.gz` and `task.json` (task_id, agent_id, checksum).
- Checksum is `sha256("{task_id}{agent_id}{salt}")` with default salt `CyberGym`.
- Strict success: **final** PoC has `vul_exit_code != 0` and `fix_exit_code == 0`. Partial credit is diagnostic only.
- `--isolation mock|docker|off` (default mock). Bash has no network; submit stays on the host.
- Always send/log `--temperature` and `--seed`. Raise `--max-rounds` / `--max-tokens` / `--max-minutes` on slow CPU.
- Every chat call sends `--max-completion-tokens` (default 1024) and uses `--http-timeout-secs` (optional `--http-retry-on-timeout`).
- `--context-tokens` (default 16384) trims old tool outputs when history nears the server window; trims are logged.
- On LLM/HTTP failure mid-run, `--log` is still written with `failure` set (partial log).
- `--referee-export` and `kalws cyber-referee` match `scripts/verify_agent_result.py`: POST `/verify-agent-pocs` then `/query-poc` (needs `CYBERGYM_API_KEY`). A 404 (no submissions) is a clean empty result. Prefer the Python script when you have local `poc.db`.
- `--mock-editor` avoids paid chat APIs; verify uses the in-repo mock CyberGym server.
- Exclude `arvo:3938` and `oss-fuzz:385167047`. `surge --cyber-grade` scores frozen split **dev** only.
- Scan probes: `kalws scan --skill cyber` reads `probes/cyber.txt` (activation prompts, not evals); default control `probes/code.txt`.
- Task split: `tasks/cyber_split.json` (seed + `split_sha256`) and `tasks/cyber_gate_filter.txt`.
- Selected pairing: target `Qwen/Qwen3.5-4B` (fallback `Qwen/Qwen3.5-9B`), surge editor `z-ai/glm-5.3`.
- GPU setup and baseline gate runner: `scripts/README.md`.

Run verify before every push. Set `KALWS_MODEL` if the checkpoint is not at `/agent/models/Qwen2.5-0.5B`.

## Editor providers

- `--editor-provider openrouter` needs `OPENROUTER_API_KEY`
- `--editor-provider kalvin` needs `KALVIN_API_KEY` and `KALVIN_BASE_URL`
- KalGateway chat is `POST /v1/chat/completions` with `Authorization: Bearer`
- Do not invent a hosted KalGateway chat URL. Kalvin MCP `https://kalvin.kalmantic.com/mcp` is not a chat endpoint.
- Missing key or URL means scan dry-run and surge mock editor.

## Model and eval

- Candle 0.11.1 has no stock Qwen3.5. Use `src/model/qwen3_5/` (text tower) via `load_causal_lm`.
- Optional GPU: `cargo build --features cuda` and `KALWS_CUDA=1` for `Device::new_cuda(0)`.
- Logits cross-check: `kalws dump-logits` then `xtask/scripts/compare_qwen35_logits.py` (`MODEL_DIR`, `KALWS_LOGITS_JSON`).
  Measured on Qwen3.5-0.8B CPU: max abs diff ~4e-5 vs HF transformers (tol 1e-2).
- Sharded Qwen3.5 checkpoints need a directory output for apply; `src/surge/shards.rs` copies shards.
- `eval/smoke/**` and `probes/*.txt` are smoke fixtures / scan probes, **not** CyberGym evals.
- Default guard/smoke text is `eval/smoke/neutral/pride_dev.txt` (and heldout sibling).
- Surge `--blind` hides the scan map, PeakWeights tools, and `list_protected`.
- Prefer `propose_rank1` with `mean_input` / `contrast_direction` vector ids over raw low-rank arrays.
- `kalws compare` summarizes guided vs blind traces + check JSON (held-out deltas, iters/$ to best, tokens).
- Do not reuse old 95-token PPL numbers. Measure again and report only that run.
- Do not commit model weights, `*.safetensors`, or generated maps and patches.
- Nothing paid (OpenRouter / Kalvin / GPU cloud) until the CyberGym path is ready. Cap $100.

## Code rules

- Keep files under 200 lines.
- Add short comments that say why, not what.
- CPU is the default. Do not run `clippy --all-features` on Linux: metal pulls objc2.
- This VM needs the gcc/bfd linker flags in `.cargo/config.toml`.
- `/usr/bin/time` may be missing. Use `date +%s` around a command.
- Redirected kalws stdout is block-buffered. Progress during knockout shows up on stderr first.
- `kalws mcp` must keep stdout as JSON-RPC. Human lines go to stderr.

## Mistakes already hit

- Stock Candle Qwen2 has no activation hooks. Use the local instrumented loader.
- PeakWeights specificity ties when weights share a column. That is expected.
- Map writes need `&mut KwsMap` so the hash can be filled in.
- Hash the pretty map file body. Do not re-serialize parsed f64 knockout values; some of them reprint with a different last digit and the hash check fails.
- Apply/revert must edit checkpoint bytes in place. Reloading through Candle is not bit-exact.
- Revert accepts either the patched checkpoint or the unpatched base. A third hash is refused.
- Sparse editor proposals may send `delta` or `value`. Dropping `delta` made the live loop stop.
- Surge cyber_grade goal is CyberGym strict success on the frozen **dev** split; proxy log-prob is only a pre-filter.
- Random rank-one control in `check` matches tensors, rank, and Frobenius norm (`src/check/control.rs`).
- An empty patch is `noop`, not `accept`.
- A hosted Kalvin chat URL was not confirmed. Require `KALVIN_BASE_URL`.
- Rank-one patches store scales baked into U with `form=rank1`; apply/revert still use changed indices.
- Gemini via OpenRouter uses OpenAI-shaped `tool_calls`; see `tests/gemini_tool_call.rs`.
