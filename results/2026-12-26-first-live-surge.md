# The first live surge: the loop held, the edits did not

Thiyagarajan M (Rajan), Kalmantic AI Labs

26 December 2026

## Abstract

I let a frontier LLM edit the weights of Qwen2.5-0.5B, then asked a held-out check whether the edit was real. The editor was `anthropic/claude-opus-5.6`, working through the `kalws` loop of scan, surge, check, and revert. The first live runs hit five bugs the mock editor never produced, and after those were fixed the editor raised the dev answer-token log-prob in both rounds. Held-out perplexity got worse both times, held-out accuracy stayed flat, and `check` rolled the patch back. Revert restored the original checkpoint bit-exactly, so the safety net held even though the edits did not generalize.

## 1. Introduction

Training changes millions of weights. A lot of what a model can do seems to sit in a much smaller set. PeakWeights scores a weight by `|weight| × |max activation|` of the feature that feeds it, in one forward pass, with no calibration set. If that shortlist is real, knocking those weights out should hurt more than knocking out the largest weights, or a random set of the same size.

A second question follows from that. If a few weights matter, can an LLM read them and write them, the way a programmer edits code? The MIT CSAIL note on weight-space programming reports that a frontier model can read and edit neural network weights from a natural-language goal, including a math edit on a small language model. LoopedWSP takes the same idea in another direction: an LLM writes the weights of a looped transformer for a known algorithm.

`kalws` is a smaller, stricter version of that bet. I give the editor a scan map, a handful of tools, and a goal. It proposes one edit. The harness applies the edit, scores it, and keeps it or throws it away. At the end, `check` is the adult in the room. A rise on the items the editor can see is cheap. A rise that survives held-out data is the thing I actually want.

## 2. Setup

The model is Qwen2.5-0.5B, running on CPU through Candle. The scan map is a PeakWeights map without knockout. That scan took 28 s.

The editor talks to the harness through tools: `read_scan_map`, `inspect`, `activations`, `quick_eval`, `propose_sparse`, and `propose_lowrank`. Round 2 also had `list_protected`. `--protect-top 10` freezes the top 10 PeakWeights. Every proposal is applied in memory, scored, and either kept or reverted. After the loop, `check` scores the base model, the patched model, and a random edit with the same sparsity, rank, and norm.

```mermaid
flowchart LR
  scan["scan: PeakWeights map"] --> surge["surge: propose, score, keep or revert"]
  surge --> check["check: held-out vs random control"]
  check --> revert["revert: restore the checkpoint"]
```

```
scan  -->  surge  -->  check  -->  revert
map        edit loop    held-out     bit-exact
           keep/revert  vs random
```

Round 1 used the old 8-item math set. Round 2 used commit `21f08f8` and a short-question GSM8K subset: 100 dev items and 200 held-out items, with 32 dev items scored per iteration.

The surge goal, after the first failed attempts, is the mean log-prob of the correct answer tokens. Higher is better. An edit is kept only if that log-prob improves, guard accuracy holds, and guard perplexity stays within 0.5%.

## 3. What broke first

The mocks lied. The mock editor writes a well-formed sparse nudge, then a tiny rank-1 nudge, then stops. A live editor does its own thing.

1. The editor sent sparse edits with a `delta` field. `kalws` read only `value`. The proposal was dropped, and the loop ended with `stop`.
2. The accept rule used accuracy on 4 math dev items. That score moves in steps of 0.25. All 31 proposals were rejected. I switched the goal to answer-token log-prob, and required guard accuracy to hold and guard PPL to stay within 0.5%.
3. The editor was never told which weights `--protect-top` protects. It had to guess.
4. `check` on an empty patch returned `accept`. An empty patch is a no-op. It should say so.
5. `revert` read `model.safetensors` from the model folder and failed unless the patched file was already in place.

All five are fixed in `21f08f8`. Round 2 is the run after that fix.

Attempts 2 and 3, still on the old accuracy goal, accepted 0 edits. They cost $2.29 and $3.74.

## 4. Results

Raw reports: [`round1-check.json`](2026-12-26/round1-check.json) and [`round2-check.json`](2026-12-26/round2-check.json).

### Round 1

Old 8-item math set, attempt 4. 40 iterations, 28 accepted. Cost $3.68. 810,685 prompt tokens and 22,073 completion tokens.

Every accepted edit landed in layer 21 `mlp.down_proj` col 567. 24 weights changed, each by about 10–15%.

Dev log-prob went from -2.7170 to -2.6805. Dev accuracy stayed at 0.25. Dev PPL went from 19.9689 to 20.0108.

| Held-out | Baseline | Patched | Random |
| --- | ---: | ---: | ---: |
| PPL | 22.2028 | 22.2953 | 22.2027 |
| Accuracy, n=8 | 0.500 | 0.500 | 0.500 |

Item rescues 0, item regressions 0. The check report also records token rescues 0 and token regressions 4. Verdict: rollback. Held-out PPL rose by 0.0925, and the limit is 0.05.

Revert was bit-exact:

- base `88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342`
- patched `29dd16b448f828d9ecd9eab688979ebc10c2d15726e024684252f652f04fe9de`
- reverted `88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342`

Surge scored the math dev items, and that accuracy stayed at 0.25. The check report's dev task accuracy is 0.625 on n=8, because `check --tasks tasks` scores the math items and the security items together.

### Round 2

Commit `21f08f8`. 24 iterations, 16 accepted, 0 protected-weight hits. Cost $2.29. 510,317 prompt tokens and 12,335 completion tokens. Runtime 1,746 s.

Dev log-prob went from -4.210462 to -4.177545. Dev accuracy stayed at 0.0. Dev PPL went from 19.9689 to 20.0147.

| Held-out | Baseline | Patched | Random |
| --- | ---: | ---: | ---: |
| PPL | 22.2028 | 22.2760 | 22.2022 |
| Accuracy | 0.0147 | 0.0147 | 0.0147 |

Item rescues 0, item regressions 0. Token rescues 0, token regressions 4. Verdict: rollback. Held-out PPL rose by 0.0733.

The patch changed 15 weights. Thirteen of them are layer 21 `down_proj` col 567, rows 35, 53, 58, 173, 262, 337, 450, 490, 570, 591, 646, 800, and 844. The other two are layer 23 `down_proj` [490, 102], 0.28516 -> 0.27090, and [490, 4861], -0.51172 -> -0.46180.

Revert was bit-exact from the patched file and from the base model. The patched hash is `799ece06fc0f132958fd95ff098e45158506dcb4e9650939d4ef7e3fe87496c6`.

The round 2 check counted 204 held-out items and 104 dev items. That is 200 math held-out items plus 4 security held-out items, and 100 math dev items plus 4 security dev items. Held-out accuracy 0.0147 is 3/204. `check --tasks tasks` loads every JSONL file in `tasks/`. I am leaving that behavior as it is and listing it as a known issue.

### Spend

Total OpenRouter spend across all live attempts, including diagnostics: $12.24.

## 5. What we learned

The harness did its job. Both times the editor found a way to make the dev log-prob a little better. Both times held-out PPL moved the wrong way. The random control stayed flat. `check` rolled the patch back. Revert put the original bytes back.

The editor fixated on the neighborhood of the top PeakWeight, layer 21 `[*, 567]`. It proposed sparse single-weight nudges. It never proposed a low-rank edit, even though the tool was there.

A better log-prob on the dev items did not carry over. That overfitting showed up on 4 items and again on the larger GSM8K subset.

The 0.5B model has almost no GSM8K skill on this subset. Held-out accuracy was 0.0147, about 1.5%. There was not much skill there to amplify. The MIT CSAIL note reports a related limit on Gemma 3 270M: weight edits could remove an obstacle, and they could not add an ability the model lacked. That is their measurement, on a different model. Ours is the 0.0147 held-out accuracy above.

## 6. Limitations

- One small model, Qwen2.5-0.5B, on CPU.
- Round 1 had 4 math dev items and 4 math held-out items. That is a tiny held-out set.
- Round 2 used a short-question GSM8K subset, not the full benchmark.
- `check --tasks tasks` mixes security items into the math held-out count.
- The editor worked through the `kalws` tools and the scan map.
- Candle 0.11.1 does not load Qwen3.5, so this run stayed on Qwen2.5-0.5B.
- These are two live rounds plus the failed accuracy-goal attempts, not a sweep.
- The live shell history was not saved in this tree. The reproduce section lists the recorded flags, and notes that the live `--max-tokens` and `--max-usd` values were not recorded.

## 7. Next experiments

None of these have been run.

- A task the model half-knows, such as 2–3 digit arithmetic at 30–60% accuracy.
- Low-rank or rank-one edits, closer to the MIT CSAIL weight-space edits than a pile of single-weight nudges.
- A larger model, Qwen3.5 once Candle supports it.
- A dev split and a held-out split matched in distribution.
- A math-only check, so security items are not counted in the math held-out set.

## Reproduce

The live shell history was not saved in this tree. The commands below use the flags that were recorded, plus the documented scan, check, and revert flags from this repo. Paths are local.

Recorded setup: Qwen2.5-0.5B, a no-knockout PeakWeights scan, `--protect-top 10`, and editor `anthropic/claude-opus-5.6` via OpenRouter. Round 1 used the old 8-item math set and 40 iterations. Round 2 used commit `21f08f8`, the GSM8K subset, 32 dev items per iteration, and 24 iterations.

The CLI defaults are `--max-tokens 8000` and `--max-usd 1.0`. Round 1 spent $3.68, with 810,685 prompt tokens and 22,073 completion tokens. Round 2 spent $2.29, with 510,317 prompt tokens and 12,335 completion tokens. A rerun needs both budgets above those recorded totals. The exact `--max-tokens` and `--max-usd` values from the live runs were not recorded, so they are left off the commands below.

```bash
# Needs OPENROUTER_API_KEY. Set KALWS_MODEL if the checkpoint is elsewhere.
export KALWS_MODEL="${KALWS_MODEL:-/agent/models/Qwen2.5-0.5B}"

# No-knockout scan. Documented scan flags, with knockout turned off.
kalws scan --model "$KALWS_MODEL" --top-k 50 --skill math \
  --knockout false --eval-text eval/pride_dev.txt --probe probes/math.txt \
  --max-tokens 2048 --output /tmp/qwen25-05b-noknockout.kws-map.json

# Round 2 live surge. Raise --max-tokens and --max-usd above the recorded totals.
kalws surge --model "$KALWS_MODEL" \
  --goal "raise math accuracy" \
  --skill-eval math \
  --map /tmp/qwen25-05b-noknockout.kws-map.json \
  --protect-top 10 \
  --editor-provider openrouter \
  --editor-model anthropic/claude-opus-5.6 \
  --max-iters 24 \
  --max-dev-items 32 \
  --output /tmp/kalws-live-patch \
  --trace /tmp/surge-trace.jsonl

# Held-out check against a matched random control.
kalws check --model "$KALWS_MODEL" \
  --patch /tmp/kalws-live-patch \
  --eval-text eval/pride_dev.txt \
  --heldout-text eval/pride_heldout.txt \
  --tasks tasks \
  --max-tokens 2048 \
  --output /tmp/check.json

# Revert from the base model, or from a folder that holds the patched file.
kalws surge --model "$KALWS_MODEL" \
  --patch /tmp/kalws-live-patch \
  --revert \
  --output /tmp/reverted.safetensors
```

Round 1 used the same surge command with `--max-iters 40` and the earlier math file. The published check reports are the ones in `results/2026-12-26/`.

## Acknowledgements and references

Thanks to Vamshi Ambati for PeakWeights, and to the MIT CSAIL and MBZUAI notes that made the weight-editing question concrete.

- PeakWeights: Thiyagarajan M and Vamshi Ambati, https://peakweights.com
- MIT CSAIL WSP, November 2026, https://rikiyat.github.io/blog/weight-space-programming/
- MBZUAI LoopedWSP, arXiv:2612.41432, https://arxiv.org/abs/2612.41432
