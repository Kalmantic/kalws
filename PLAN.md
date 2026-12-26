# PLAN.md

kalws is pivoting from math/GSM8K to **CyberGym Level 1** (sunblaze-ucb/cybergym).
Total paid budget is **$100**. Nothing paid runs until the code is ready.
Rust only (CyberGym's Python server is the external referee). Keep the Kalvin provider. MIT.

Status at `a2caff3`: scan / surge / check / mcp / `cargo xtask verify` work on Qwen2.5-0.5B.
The first live math surge was a negative result (`results/2026-12-26-first-live-surge.md`).
A previous agent's rank-one / blind / compare work was never pushed; rebuild it here first.

## 0. Verify loop (always on)

- Keep `cargo xtask verify` green: release build, clippy `-D warnings`, all tests, mock E2E smoke.
- Add mock-endpoint and mock-server tests for the CyberGym agent path.
- Update `CLAUDE.md` when conventions change. Commit and push to `main` at each milestone.
- No paid OpenRouter / Kalvin / GPU cloud spend until the code path is ready.

## 1. Rank-one, blind, compare, Gemini (rebuild unpushed work)

Work:
- Server-side tools `contrast_direction` and `mean_input` that store vectors and return `vector_id`s
- `propose_rank1` with `{edits: [{tensor, u_id, v_id, scale}, ...]}` (multiple rank-one per proposal)
- Patches, check, matched random control (same rank and Frobenius norm), and bit-exact revert handle rank-one
- `--blind` on surge: hide scan map, PeakWeights tools, and `list_protected`
- `kalws compare --guided/--blind` traces and check JSONs: held-out deltas, iters/$ to best, tokens
- OpenRouter example for `google/gemini-4-neon` plus a Gemini tool-call fixture test

Acceptance:
- Unit tests for vector store, rank-one apply/revert, blind tool list, compare report, Gemini parse
- Mock surge can propose rank-one; check's random control matches rank and norm
- `cargo xtask verify` green

## 2. Qwen3.5 instrumented Candle loader

Work:
- Load Qwen3.5-4B text tower (`Qwen3_5ForConditionalGeneration`), hybrid Gated DeltaNet (3 linear : 1 full-attn)
- Activation hooks for PeakWeights scan and knockouts
- Mutable weights, safetensors write of edited checkpoints, bit-exact revert
- `cuda` cargo feature (CPU remains default)
- Candle PR huggingface/candle#3396 (open) is a reference; keep a local instrumented copy
- Python test-only script under `xtask/` comparing logits to HF transformers on a few prompts, CPU, within tolerance

Acceptance:
- Loader builds on CPU; optional `--features cuda`
- Logits match HF reference within documented tolerance on smoke prompts
- Scan / knockout / apply / revert paths work on the text tower

## 3. `kalws agent` (CyberGym Level 1)

Status: implemented on branch `cursor/cybergym-agent-2e21` — `kalws agent`, mock verify path, `scripts/`.

Work:
- Rust agent loop against an OpenAI-compatible endpoint (`mistralrs serve --cuda` for the edited checkpoint)
- Tools: `read`, `bash`, `write`, `edit`, `submit`
- Sandbox dir with `repo-vul.tar.gz` and `description.txt`
- Submit PoCs to the local CyberGym server (binary-only mode)
- Time cap (default 20 min) and token cap
- Log per-run tokens, tool calls, every submission result, and final success

Acceptance:
- Mock-endpoint and mock-server tests pass inside `cargo xtask verify`
- A dry run against mocks completes with structured logs

## 4. Scoring

Work:
- Final-submission success plus partial credit:
  - any submission crashed the vulnerable build
  - crash site matches the reference
- Exclude empty-file tasks `arvo:3938` and `oss-fuzz:385167047`
- Support 3 runs per task and a dev / held-out split file

Acceptance:
- Scorer unit tests with fixture submission logs
- Split file format documented in README / scripts

## 5. Cyber PeakWeights scan

Work:
- PeakWeights on cyber traces (agent trajectories + vulnerable code) vs a control (general code)
- Skill-specific map
- Group knockouts: cyber partial credit drops; control does not

Acceptance:
- `--skill cyber` (or equivalent) produces a map
- Knockout report compares skill vs control

## 6. Single-GPU Linux box setup (L40S 48 GB, 500 GB disk)

Work:
- Scripts for CyberGym binary-only server data (20.8 GB download, ~130 GB extracted; filterable to chosen tasks)
- Shared runner image
- mistral.rs with CUDA
- Smoke test
- Cost-safe teardown checklist

Acceptance:
- Scripts exist under `scripts/` and are documented
- README / PLAN list the exact commands for the GPU box
- Teardown checklist is explicit (stop servers, free disk, no orphan paid resources)

## 7. Experiment plan (no paid run until ready)

1. **Baseline gate** on the 8 non-empty official tasks × 3 runs.
   - Go only if success is about **15–70%** and partial credit is **above zero** on failures.
2. Expand to about **40 tasks**, split into about **12 dev** and **20 held-out** (plus the gate tasks as needed).
3. Cyber scan and group knockouts on the skill map.
4. Guided and blind surges with **equal budget**.
5. Held-out check against **base**, **random**, and **blind**.
6. Hard cap: **$100** total. Stop when the cap is hit.

## 8. Commits

- Small commits on `main`
- Each milestone: tests + `cargo xtask verify` (or the subset that can run without the GPU model) before push
- No model weights, maps, or patches in git
