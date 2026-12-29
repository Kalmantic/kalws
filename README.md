# kalws (KalWeightSpace)

The model whisperer: teach a model without training it.

`kalws` is a weight space programming CLI from Kalmantic AI Labs. It is built on PeakWeights by Thiyagarajan M and Vamshi Ambati ([https://peakweights.com](https://peakweights.com)). The tool finds the few weights that matter in a small LLM and edits those weights directly. Scan finds them. Surge programs them. Check verifies the edit.

The project is MIT-licensed and pure Rust. It loads Hugging Face checkpoints with Candle, memory-maps safetensors, and runs on CPU by default.

## Why this exists

Training changes millions of weights. Many skills live in a tiny set of parameters. PeakWeights scores each weight by `|weight| × |max activation|` of the feature that feeds it. A knockout then checks whether zeroing that weight actually moves loss.

If a shortlist is real, knocking it out should hurt more than knocking out the largest weights, or a random set of the same size.

## Models

- **Qwen2.5-0.5B** (`Qwen2ForCausalLM`): default smoke path; local instrumented Candle loader with PeakWeights hooks.
- **Qwen3.5** text tower (`Qwen3_5ForConditionalGeneration`): local instrumented loader under `src/model/qwen3_5/` (hybrid Gated DeltaNet + full attention). Published Candle 0.11.1 has no stock Qwen3.5. Optional `--features cuda` + `KALWS_CUDA=1`.
- Logits cross-check: `kalws dump-logits` then `xtask/scripts/compare_qwen35_logits.py`. Measured on Qwen3.5-0.8B CPU vs HF transformers: max abs diff ~4e-5 (tol 1e-2).

Target domain is **CyberGym Level 1** (see `PLAN.md`). Paid budget cap: **$100**.

## Install and build

You need a recent Rust toolchain (`rust-version` 1.85 or newer).

```bash
git clone https://github.com/Kalmantic/kalws.git
cd kalws
cargo build --release
```

The binary is `target/release/kalws`. CPU is the default. Metal is optional:

```bash
cargo build --release --features metal
```

Run the tests with:

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo xtask verify
```

`cargo xtask verify` builds the release binary, runs clippy with `-D warnings`, runs every test, a mock CyberGym agent path, then a fast Qwen2.5-0.5B smoke when `KALWS_MODEL` (or `/agent/models/Qwen2.5-0.5B`) is present.

Point `--model` at a local folder, or pass a Hub id such as `Qwen/Qwen2.5-0.5B`. A Hub id downloads `config.json`, `tokenizer.json`, and `model.safetensors` into `~/.cache/kalws/models`. Set `HF_TOKEN` if the repo needs auth. Set `KALWS_CACHE` to change the cache folder.

## Commands

### `kalws scan`

Loads a model, scores PeakWeights, optionally ranks a skill, optionally knocks out a shortlist, and writes a hashed `kws-map-2` JSON file tied to the base model hash.

```bash
kalws scan --model /path/to/Qwen2.5-0.5B --top-k 50 \
  --skill math \
  --eval-text eval/smoke/neutral/pride_dev.txt \
  --max-tokens 2048 \
  --output qwen25-05b.kws-map.json
```

Scoring matches the PeakWeights package:

- dummy input is `"0 1 2 ... 15"`
- a few generic prompts can only raise the per-feature max
- `max_a[j] = max over tokens of |x[t, j]|`
- `score[i, j] = |W[i, j]| * max_a[j]`
- 1-D tensors are skipped
- each tensor keeps a local top list, then a global top-K heap

`--skill math`, `--skill security`, or `--skill cyber` loads `probes/<skill>.txt`. Scan then scores PeakWeights on those skill probes and on the general prompts, and ranks the skill shortlist both by raw skill PeakWeights and by specificity `skill_score / general_score`.

Knockout zeros one weight, measures perplexity on the eval text, then restores it. The same sweep runs for a magnitude-only shortlist and a random shortlist of the same size. A weight is confirmed critical when its eval ΔPPL is larger than the worst random knockout.

`--agent` starts an editor loop. Choose the backend with `--editor-provider openrouter|kalvin` and the model with `--editor-model`. The agent can call `inspect`, `score`, and `knockout`. If the provider key is missing, or `--dry-run` is set, the local tools still run.

`--knockout false` skips the sweep. `--metal` selects Metal only when the binary was built with `--features metal`.

The map stores `map_sha256`, the hash of the map body. A later read rejects a map whose hash does not match.

### `kalws surge`

Surge has three jobs: run the editing loop, apply or revert a patch, or build a zeroing patch from a scan map.

```bash
# Editing loop. Without a provider key this uses the mock editor.
kalws surge --model /path/to/Qwen2.5-0.5B \
  --goal "raise math accuracy" \
  --skill-eval math \
  --map qwen25-05b.kws-map.json \
  --protect-top 10 \
  --max-iters 4 \
  --max-tokens 8000 \
  --max-usd 1.0 \
  --editor-provider kalvin \
  --editor-model kalvin-coder \
  --mock-editor \
  --output kalws-patch \
  --trace surge-trace.jsonl
```

The editor may read the scan map, list the protected PeakWeights, inspect a tensor, row, column, or weight, compute probe activations, propose a sparse edit, propose a rank-r update `W = W0 + scale * U V^T`, and run a quick eval. A sparse edit is `{tensor, row, col, value}` (absolute weight) or `{tensor, row, col, delta}` (added to the live weight). A malformed proposal is returned to the editor with a reason. Each accepted or rejected proposal is kept in the iteration history and in the JSONL trace, including the editor messages.

Each proposal is applied in memory and scored on the dev split. The goal metric is the mean log-prob of the correct answer tokens. Accuracy on a few items moves in steps that are too coarse for small edits. The edit is kept only if that log-prob improves, guard accuracy holds, and guard PPL stays within 0.5%. Otherwise the weights are restored. `--protect-top K` refuses any edit that would change the top K PeakWeights, and the editor is shown that frozen set. `--max-dev-items` caps how many dev items each iteration scores (`0` means all; the default is 32). `--max-iters`, `--max-tokens`, and `--max-usd` stop the loop.

```bash
# Build a zeroing patch from a scan map.
kalws surge --model /path/to/Qwen2.5-0.5B \
  --from-map qwen25-05b.kws-map.json \
  --output kalws-patch

# Apply writes a new safetensors file. Header and metadata stay intact.
kalws surge --model /path/to/Qwen2.5-0.5B \
  --patch kalws-patch \
  --output /tmp/patched.safetensors

# Revert works from the patched file or from the unpatched base model.
kalws surge --model /path/to/Qwen2.5-0.5B \
  --patch kalws-patch \
  --revert \
  --output /tmp/reverted.safetensors
```

A patch is a directory with `manifest.json` and `delta.json`. The manifest stores the base model hash and a sha256 for each edited tensor. The delta stores sparse indices and values, or rank-r factors, plus the original values of every changed index. Apply and revert edit checkpoint bytes in place, so a round trip is bit-exact. Legacy single-file `kws-patch-1` JSON is still readable.

### `kalws check`

Check scores the base model, the patched model, and a matched random edit with the same sparsity, rank, and norm. It uses a dev split and a held-out split. Surge is expected to see only the dev split.

```bash
kalws check --model /path/to/Qwen2.5-0.5B \
  --patch kalws-patch \
  --eval-text eval/smoke/neutral/pride_dev.txt \
  --heldout-text eval/smoke/neutral/pride_heldout.txt \
  --tasks tasks \
  --max-tokens 2048 \
  --min-goal-delta 0.0 \
  --max-guard-drop 0.0 \
  --max-ppl-increase 0.05 \
  --output check.json
```

Built-in evals:

- perplexity on the bundled Pride and Prejudice excerpt, several thousand tokens, scored in 256-token windows
- JSONL multiple-choice and exact-match items in `tasks/math.jsonl` and `tasks/security.jsonl`
- a guard set of general items in `tasks/guard.jsonl`

Exact-match items are scored teacher-forced: one forward of `prompt + answer`, correct when every answer token is the model's argmax. That keeps a few hundred GSM8K items CPU-feasible on Qwen2.5-0.5B.

The report includes baseline vs patched vs random, per-item rescues and regressions, token rescues and regressions, a Wilson interval for accuracy, a bootstrap interval for perplexity, and a verdict. An empty patch returns `noop` / `patch made no weight change`. Any other patch returns `accept` or `rollback`. Thresholds are `--min-goal-delta`, `--max-guard-drop`, and `--max-ppl-increase`. The command prints a human summary and JSON.

`eval/smoke/neutral/pride_*.txt` is a public-domain Project Gutenberg excerpt used only as a **smoke / guard PPL fixture**, not as the project eval. Real skill measurement is CyberGym Level 1 strict final-submission success. `tasks/math.jsonl` is 100+200 GSM8K smoke items (MIT, Copyright 2021 OpenAI). `tasks/security.jsonl` and `tasks/guard.jsonl` are original MIT smoke items. See `eval/LICENSE.txt`, `eval/smoke/README.md`, and `probes/README.md`.

### Editor providers

`--editor-provider openrouter` calls `https://openrouter.ai/api/v1/chat/completions` with `OPENROUTER_API_KEY`. Model ids look like `openai/gpt-4o-mini`, `anthropic/claude-3.5-sonnet`, or `google/gemini-2.0-flash`.

`--editor-provider kalvin` calls KalGateway, the OpenAI-compatible gateway that serves Kalvin models. Confirmed KalGateway routes, from [Kalmantic/KalGateway](https://github.com/Kalmantic/KalGateway) `docs/proxy.md`:

- `POST /v1/chat/completions`
- `GET /v1/models`
- caller key as `Authorization: Bearer ...`

The documented self-hosted bases are `http://127.0.0.1:8080/v1` for the Docker launcher and `http://127.0.0.1:8000` plus `/v1/chat/completions` for a source build. Kalvin's hosted MCP is `https://kalvin.kalmantic.com/mcp`. That URL is an MCP endpoint, not a chat-completions URL. No public hosted KalGateway chat URL was confirmed, so the Kalvin provider does not invent one.

Set:

```bash
export KALVIN_BASE_URL=http://127.0.0.1:8080/v1
export KALVIN_API_KEY=ki_...
kalws surge --model /path/to/Qwen2.5-0.5B \
  --goal "raise math accuracy" \
  --editor-provider kalvin \
  --editor-model kalvin-coder
```

`--editor-model` is a KalGateway alias. Kalvin `list_models` includes ids such as `kalvin-coder`, `gpt-4.1`, and `claude-sonnet-4`. If `KALVIN_API_KEY` or `KALVIN_BASE_URL` is missing, scan stays in dry-run and surge uses the mock editor.

### `kalws agent`

CyberGym Level 1 agent loop: OpenAI-compatible chat (for example `mistralrs serve --cuda`), tools
`read` / `bash` / `write` / `edit` / `submit`, and HTTP submit to a local CyberGym server's
`/submit-vul` endpoint. The sandbox directory holds `description.txt`, optional `repo-vul.tar.gz`,
and optional `task.json`.

```bash
kalws agent --sandbox /path/to/task_bundle \
  --cyber-url http://127.0.0.1:8666 \
  --editor-provider kalvin \
  --editor-model your-model \
  --log runs/agent-log.json

# No paid API: scripted mock loop (also exercised by cargo xtask verify)
kalws agent --sandbox /path/to/task_bundle \
  --cyber-url http://127.0.0.1:8666 \
  --mock-editor --log runs/mock-log.json
```

GPU box setup and teardown: [`scripts/README.md`](scripts/README.md). Task split:
[`tasks/cyber_split.json`](tasks/cyber_split.json).

### `kalws mcp`

`kalws mcp` is a stdio MCP server. Kalvin or any MCP client can call `scan`, `surge`, and `check`.

```bash
kalws mcp
```

Example `tools/call` arguments:

```json
{"name":"scan","arguments":{"model":"/path/to/Qwen2.5-0.5B","skill":"math","top_k":50}}
{"name":"surge","arguments":{"model":"/path/to/Qwen2.5-0.5B","goal":"raise math accuracy","mock_editor":true}}
{"name":"check","arguments":{"model":"/path/to/Qwen2.5-0.5B","patch":"kalws-patch"}}
```

Human progress goes to stderr so stdout stays JSON-RPC.

## Architecture

```
src/cli.rs              clap subcommands
src/editor.rs           openrouter | kalvin editor providers
src/mcp.rs              stdio MCP server
xtask/                  `cargo xtask verify`
src/hub.rs              local folder or Hub download
src/hash.rs             sha256 of the checkpoint
src/eval.rs             tokenizer, NLL, perplexity
src/tasks.rs            JSONL multiple-choice and exact-match items
src/model/              CausalLm trait, device selection
src/model/qwen2/        instrumented Qwen2 load, forward, edit
src/scan/peakweights.rs PeakWeights score and top-K
src/scan/skill.rs       skill vs general specificity
src/scan/knockout.rs    one-weight sweeps and confirmation
src/scan/agent.rs       editor loop or dry-run
src/scan/map.rs         hashed kws-map-2 JSON
src/surge/              editing loop, sparse and low-rank patches
src/check/              held-out comparison and verdict
```

Knockout runs one edit at a time on a single loaded model. PeakWeights row scoring is parallel. Long perplexity evals are scored in 256-token windows.

## Results

The first live surge is written up in [`results/2026-12-26-first-live-surge.md`](results/2026-12-26-first-live-surge.md). The pipeline applied, scored, and rolled back the edits. The edits did not generalize. Raw check reports are in `results/2026-12-26/`.

## Measured results

These numbers come from this tree on Qwen2.5-0.5B at `/agent/models/Qwen2.5-0.5B`.
Model hash `87d9bcc934ee5909a0b3ab5b55bff921a96bd70bfb05e8d632c37c5c03462dd8`.
Eval text is `eval/smoke/neutral/pride_dev.txt` and `eval/smoke/neutral/pride_heldout.txt`, truncated to 2048 tokens.
No OpenRouter or Kalvin key was set, so the editor stayed in dry-run and mock mode.

### Scan

```bash
kalws scan --model /agent/models/Qwen2.5-0.5B --top-k 50 --skill math \
  --knockout true --eval-text eval/smoke/neutral/pride_dev.txt --probe probes/math.txt \
  --max-tokens 2048 --output /tmp/qwen25-05b.kws-map.json
```

- Runtime 2000.4s
- Baseline PPL 19.9689 on 2040 tokens
- Top PeakWeight: `model.layers.21.mlp.down_proj.weight[62, 567]`, score 1060.8109
- Top math skill PeakWeight is the same weight, skill score 1106.1077
- Top math specificity is `model.layers.2.mlp.down_proj.weight[62, 813]`, specificity 1.0566
- Specificity ties are expected: PeakWeights shares a column, so weights on the same input feature get the same ratio
- PeakWeights knockout: confirmed 39/50, mean ΔPPL 2.2809, median 0.1147, max 93.2092, group ΔPPL 37871.9233
- Magnitude knockout: confirmed 1/50, mean ΔPPL 0.0001, group ΔPPL 0.0071
- Random knockout: confirmed 0/50, mean ΔPPL 0.0000, max 0.0015, group ΔPPL 0.0021
- Neuron knockout of row 62: ΔPPL 0.9780
- The written map was `kws-map-2`. After a hash-stability fix, the same map was rewritten and now reads with sha256 `009e35c29a27955d8b06116ed04d5e99160da3f10595aa2329511ac0c6999788`

### Surge

```bash
kalws surge --model /agent/models/Qwen2.5-0.5B --goal "raise math accuracy" \
  --skill-eval math --map /tmp/qwen25-05b.kws-map.json --protect-top 10 \
  --mock-editor --editor-provider kalvin --max-iters 4 \
  --output /tmp/kalws-surge-patch --trace /tmp/surge-trace.jsonl
```

- Mock editor, because `KALVIN_API_KEY` and `KALVIN_BASE_URL` were unset
- Baseline skill accuracy 0.2500, guard accuracy 0.3333, guard PPL 12.1341
- Iter 0 sparse nudge rejected: goal stayed 0.2500
- Iter 1 rank-1 nudge rejected: goal stayed 0.2500
- Iter 2 stopped
- Accepted edits: 0
- Runtime 61s

### Check

The mock surge patch was empty, so check used a zeroing patch of the 50 math-specificity weights from the scan map.

```bash
kalws surge --model /agent/models/Qwen2.5-0.5B \
  --from-map /tmp/qwen25-05b.kws-map.json --output /tmp/kalws-zero-patch
kalws check --model /agent/models/Qwen2.5-0.5B --patch /tmp/kalws-zero-patch \
  --eval-text eval/smoke/neutral/pride_dev.txt --heldout-text eval/smoke/neutral/pride_heldout.txt \
  --tasks tasks --max-tokens 2048 --output /tmp/check.json
```

- Held-out PPL: baseline 22.2028, patched 57436.3358, random 22.2010
- Patched held-out PPL CI [46961.2610, 69721.1710]
- Held-out task accuracy: baseline 0.500, patched 0.000, random 0.500, n=8
- These check numbers were measured on the earlier 8-item math set, before the GSM8K import
- Dev PPL: baseline 19.9689, patched 54651.5389
- Guard accuracy: baseline 0.333, patched 0.500
- Item rescues 0, regressions 4
- Token rescues 14, regressions 735
- Verdict: rollback, held-out goal delta -0.5000 missed the threshold
- Runtime 232s
- Zeroing that specificity shortlist wrecked the model. Check rejected the patch.

Apply then revert of the zero patch restored the original checkpoint hash:

- original `88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342`
- patched `3e3c1d4556afb276f64d6a53aa2643e50fbc5923cb6041386bae04704468a792`
- reverted `88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342`

### Rank-one, blind, and compare

Server-side tools `mean_input` and `contrast_direction` return `vector_id`s. The editor
proposes `propose_rank1` with `{tensor, u_id, v_id, scale}` (multiple edits per call).
Patches use `form=rank1`; check's matched random control keeps the same rank and Frobenius norm; revert stays bit-exact.

```bash
# Blind surge: no scan map / PeakWeights tools / list_protected
kalws surge --model /path/to/model --goal "raise skill" --blind --mock-editor \
  --max-iters 4 --output /tmp/blind-patch --trace /tmp/blind.jsonl

# Compare guided vs blind traces + check JSON
kalws compare \
  --guided-trace /tmp/guided.jsonl --guided-check /tmp/guided-check.json \
  --blind-trace /tmp/blind.jsonl --blind-check /tmp/blind-check.json \
  --output /tmp/compare.json
```

OpenRouter example with Gemini (needs `OPENROUTER_API_KEY`; do not run paid calls until ready):

```bash
kalws surge --model "$KALWS_MODEL" --goal "raise cyber partial credit" \
  --editor-provider openrouter --editor-model google/gemini-4-neon \
  --blind --max-iters 4 --output /tmp/kalws-gemini-patch --trace /tmp/gemini-surge.jsonl
```

## What is still open

- Paid CyberGym baseline gate on the GPU box (8 non-empty official tasks × 3 runs; see `PLAN.md`)
- Fill `tasks/cyber_split.json` with real task ids; group knockouts on cyber vs control traces
- A hosted Kalvin/KalGateway chat URL was not confirmed; set `KALVIN_BASE_URL` (mistralrs local serve works)
- Live editor demos need a provider key; do not spend until the code path is ready ($100 cap)
- The live math surge edits did not generalize. See `results/2026-12-26-first-live-surge.md`
- Basis / transform search and a looped-transformer backend are outside scan, surge, and check

## License

MIT. See `LICENSE` and `NOTICE`.

PeakWeights scoring follows Thiyagarajan M and Vamshi Ambati, "PeakWeights: Data-Free Discovery of Critical LLM Parameters", https://peakweights.com.
