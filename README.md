# kalws (KalWeightSpace)

The model whisperer: teach a model without training it.

`kalws` is a weight space programming CLI from Kalmantic AI Labs. It is built on PeakWeights by Thiyagarajan M and Vamshi Ambati ([https://peakweights.com](https://peakweights.com)). The tool finds the few weights that matter in a small LLM and edits those weights directly. Scan finds them. Surge programs them. Check verifies the edit.

The project is Apache-2.0 and pure Rust. It loads Hugging Face checkpoints with Candle, memory-maps safetensors, and runs on CPU by default.

## Why this exists

Training changes millions of weights. Many skills live in a tiny set of parameters. PeakWeights scores each weight by `|weight| × |max activation|` of the feature that feeds it. A knockout then checks whether zeroing that weight actually moves loss.

If a shortlist is real, knocking it out should hurt more than knocking out the largest weights, or a random set of the same size.

## Model used in phase 1

The requested target was Qwen3.5-0.8B. The latest published Candle crate is `candle-transformers` 0.11.1. That crate includes Qwen2 and Qwen3, and it does not include the Qwen3.5 hybrid Gated DeltaNet architecture. Open Candle pull requests for Qwen3.5 are not in the published crate.

Phase 1 therefore uses **Qwen2.5-0.5B** (`Qwen2ForCausalLM`). It is the same family as the PeakWeights paper's Qwen2.5-7B, small enough for CPU, and supported by Candle's Qwen2 config. The loader is a local instrumented Qwen2, because stock Candle Qwen2 does not expose activation hooks or mutable weights.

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
cargo test
cargo clippy --all-targets -- -D warnings
```

Point `--model` at a local folder, or pass a Hub id such as `Qwen/Qwen2.5-0.5B`. A Hub id downloads `config.json`, `tokenizer.json`, and `model.safetensors` into `~/.cache/kalws/models`. Set `HF_TOKEN` if the repo needs auth. Set `KALWS_CACHE` to change the cache folder.

## Commands

### `kalws scan` (phase 1, working)

Loads a model, scores PeakWeights in one forward pass, optionally knocks out a shortlist, and writes a `*.kws-map.json` tied to the base model hash.

```bash
# Download Qwen/Qwen2.5-0.5B into the cache, or pass a local folder.
kalws scan --model /path/to/Qwen2.5-0.5B --top-k 50 \
  --eval-text eval/wikitext_sample.txt \
  --probe probes/code.txt \
  --output qwen25-05b.kws-map.json
```

Scoring matches the PeakWeights package:

- dummy input is `"0 1 2 ... 15"`
- a few generic prompts can only raise the per-feature max
- `max_a[j] = max over tokens of |x[t, j]|`
- `score[i, j] = |W[i, j]| * max_a[j]`
- 1-D tensors are skipped
- each tensor keeps a local top list, then a global top-K heap

Knockout zeros one weight, measures perplexity on the eval text, then restores it. The same sweep runs for a magnitude-only shortlist and a random shortlist of the same size. A weight is confirmed critical when its eval ΔPPL is larger than the worst random knockout. The harness also zeros the whole shortlist, and zeros the neuron row of the top PeakWeight.

`--probe` adds a skill-specific probe file, one prompt per line.

`--agent` starts an OpenRouter loop. Set `OPENROUTER_API_KEY`. Pick a model with `--agent-model`, for example `anthropic/claude-3.5-sonnet`, `google/gemini-2.0-flash`, or `openai/gpt-4o-mini`. If the key is missing, or `--dry-run` is set, the local tools still run and the command prints what it would have sent.

`--knockout false` skips the sweep. `--metal` selects Metal only when the binary was built with `--features metal`.

### `kalws surge` (format + sparse apply/revert)

Applies or reverts a sparse patch. The frontier-model editing loop is a TODO.

The patch format follows MIT CSAIL weight-space logs (`edit.npz` + `manifest.json`): sparse flat indices and values, or a reserved low-rank form, plus sha256 of each base tensor. kalws stores that as JSON (`kws-patch-1`) and also stores the original values so revert does not need the untouched file.

```bash
# Build a zeroing patch from a scan map.
kalws surge --model /path/to/Qwen2.5-0.5B \
  --from-map qwen25-05b.kws-map.json \
  --output zero.kws-patch.json

# Apply writes a new safetensors file. Header and metadata stay intact.
kalws surge --model /path/to/Qwen2.5-0.5B \
  --patch zero.kws-patch.json \
  --output /tmp/patched.safetensors

# Revert needs a folder whose model.safetensors is the patched file.
kalws surge --model /tmp/patched-model \
  --patch zero.kws-patch.json \
  --revert \
  --output /tmp/reverted.safetensors
```

Low-rank apply is reserved and returns an error until that form is implemented.

### `kalws check` (core comparison working)

Scores the base model, the patched model, and a matched random edit of the same size. It reports token rescues and regressions separately. `rollback` is true when the patch hurts more than the random edit.

```bash
kalws check --model /path/to/Qwen2.5-0.5B \
  --patch zero.kws-patch.json \
  --eval-text eval/wikitext_sample.txt
```

A larger held-out suite can grow later.

## Architecture

```
src/cli.rs              clap subcommands
src/hub.rs              local folder or Hub download
src/hash.rs             sha256 of the checkpoint
src/eval.rs             tokenizer, NLL, perplexity
src/model/              CausalLm trait, device selection
src/model/qwen2/        instrumented Qwen2 load, forward, edit
src/scan/peakweights.rs PeakWeights score and top-K
src/scan/shortlist.rs   magnitude and random controls
src/scan/knockout.rs    one-weight sweeps and confirmation
src/scan/agent.rs       OpenRouter loop or dry-run
src/scan/map.rs         kws-map-1 JSON
src/surge/              sparse patch format, apply, revert
src/check/              before/after comparison
src/transform.rs        hooks for later basis search and looped transformers
```

Later work can add a transform search (SVD, Fourier, rotation) in which a skill's weights become sparse, and a looped-transformer backend behind the same `CausalLm` trait.

Knockout runs one edit at a time on a single loaded model. A full Qwen2.5-0.5B f32 copy is large, so the sweep stays sequential and scoring uses the already loaded weights. PeakWeights row scoring is parallel.

## Measured results

These numbers were measured on this CPU machine (4 cores) with the release binary. The eval used only 95 tokens: `eval/wikitext_sample.txt`, truncated to 96 tokens, which scored 95 next-token predictions. Treat the table as a short sanity check on that excerpt. A 95-token eval is too small to stand in for WikiText-103 or for the paper's published 7B numbers.

Command:

```bash
kalws scan --model /path/to/Qwen2.5-0.5B --top-k 50 \
  --eval-text eval/wikitext_sample.txt \
  --probe probes/code.txt \
  --output qwen25-05b.kws-map.json
```

| Item | Measured value |
| --- | --- |
| Model | Qwen2.5-0.5B, local BF16 checkpoint |
| Model hash | `87d9bcc934ee5909a0b3ab5b55bff921a96bd70bfb05e8d632c37c5c03462dd8` |
| Scan runtime | 263.9 s |
| Baseline PPL | 10.2693 on 95 tokens |
| Top weight | `model.layers.21.mlp.down_proj.weight[62, 567]`, value 0.6328125, score 1060.8109 |
| Top-50 mix | 38 `down_proj`, 6 `gate_proj`, 6 `up_proj`; layers 2, 3, 5, 21, 23 |

Knockout comparison on Qwen2.5-0.5B, top-50 each. Confirmed means the weight's eval ΔPPL beat the worst random knockout:

| Shortlist | Confirmed | Mean ΔPPL | Median ΔPPL | Max ΔPPL | Group ΔPPL | Probe mean ΔPPL |
| --- | --- | --- | --- | --- | --- | --- |
| PeakWeights | 33 / 50 | 0.4878 | 0.0229 | 14.9318 | 155677.9292 | 5.5214 |
| Magnitude | 5 / 50 | 0.0004 | 0.0000 | 0.0070 | 0.0176 | 0.000004 |
| Random | 0 / 50 | 0.0000 | 0.0000 | 0.0009 | 0.0011 | -0.000024 |

The largest single PeakWeights knockout was `model.layers.2.mlp.down_proj.weight[62, 813]`, ΔPPL 14.9318, probe ΔPPL 100.5136. Zeroing the top PeakWeight neuron, row 62 of layer 21 `down_proj`, changed PPL by 1.0621.

The paper reports Qwen2.5-7B 4-bit PPL 11.51 → 10.63 when the top 50 PeakWeights are protected. Those 7B figures are the paper's published results. The small-model knockout table above is the local sanity check: PeakWeights knockouts move PPL far more than magnitude or random knockouts of the same size.

Surge round-trip on the same BF16 checkpoint, zeroing the top 50 map weights:

| Step | Result |
| --- | --- |
| Original file sha256 | `88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342` |
| After apply | file changed, length unchanged (988097824 bytes) |
| After revert | sha256 matched the original, `cmp` reported identical bytes |
| Apply + revert wall time | 3.38 s |

`kalws check` on that zero patch, same eval text, 12.49 s:

| Item | Measured value |
| --- | --- |
| Baseline PPL | 10.2693 |
| Patched PPL | 155688.1985 |
| Random-edit PPL | 10.2690 |
| ΔPPL | 155677.9292 |
| Rescues | 1 |
| Regressions | 41 |
| Rollback | true |

## What is stubbed

- Surge frontier-model editing loop
- Low-rank patch apply
- Basis / transform search
- Looped-transformer backend
- A full held-out check suite beyond the core comparison

## License

Apache-2.0. See `LICENSE` and `NOTICE`.

PeakWeights scoring follows Thiyagarajan M and Vamshi Ambati, "PeakWeights: Data-Free Discovery of Critical LLM Parameters", https://peakweights.com.
