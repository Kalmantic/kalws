# PLAN.md

Remaining work for kalws scan, surge, check, editor providers, and `kalws mcp`.

Status after this run: the acceptance commands below were executed. See README for the measured numbers.

Each item stays open until it has a passing test and a real run whose output was inspected.
Qwen2.5-0.5B lives at `/agent/models/Qwen2.5-0.5B` unless `KALWS_MODEL` is set.
No OpenRouter or Kalvin key is set in this environment, so live editor calls stay in dry-run or mock mode.

## 1. Scan

Work:
- Skill scan with `--skill math|security`
- Rank by raw skill PeakWeights and by specificity `skill_score / general_score`
- Write a hashed `kws-map-2` file
- Keep knockout comparison against magnitude and random shortlists

Acceptance:
- `cargo test --test skill_rank --test map_format` passes
- Real run:
  `kalws scan --model $KALWS_MODEL --top-k 50 --skill math --knockout true --eval-text eval/pride_dev.txt --max-tokens 2048 --output /tmp/qwen25-05b.kws-map.json`
- Inspected map has `format=kws-map-2`, a non-empty `map_sha256`, skill ranks, and knockout reports
- `KwsMap::read` accepts that map after the float-stable file hash check
- README records the measured baseline PPL, confirmed counts, and runtime from that run

## 2. Surge

Work:
- Editing loop with `--goal`, protect-top, budgets, and JSONL trace
- Sparse and rank-r patches in a directory with `manifest.json` and `delta.json`
- Apply and revert stay bit-exact

Acceptance:
- `cargo test --test lowrank_roundtrip --test patch_roundtrip` passes
- Real run with the mock editor, because no provider key is set:
  `kalws surge --model $KALWS_MODEL --goal "raise math accuracy" --skill-eval math --map /tmp/qwen25-05b.kws-map.json --protect-top 10 --mock-editor --max-iters 4 --output /tmp/kalws-surge-patch --trace /tmp/surge-trace.jsonl`
- Inspected trace shows propose / eval / accept or rollback
- Apply then revert restores the original `model.safetensors` sha256

## 3. Check

Work:
- Held-out eval on pride text plus JSONL tasks
- Baseline vs patched vs matched random control
- Wilson and bootstrap intervals, rescues vs regressions, accept or rollback

Acceptance:
- `cargo test --test check_verdict --test stats_and_tasks` passes
- Real run on the surge patch or a zero patch from the scan map:
  `kalws check --model $KALWS_MODEL --patch /tmp/kalws-surge-patch --eval-text eval/pride_dev.txt --heldout-text eval/pride_heldout.txt --tasks tasks --max-tokens 2048 --output /tmp/check.json`
- Inspected report has baseline, patched, and random held-out numbers, CIs, and a verdict
- README records those measured numbers only

## 4. Editor providers

Work:
- Trait `EditorProvider`
- `--editor-provider openrouter|kalvin`
- OpenRouter uses `OPENROUTER_API_KEY` and `https://openrouter.ai/api/v1/chat/completions`
- Kalvin uses KalGateway `POST /v1/chat/completions` with `Authorization: Bearer`
- `KALVIN_BASE_URL` and `KALVIN_API_KEY` come from the environment
- Missing key or URL keeps scan in dry-run and surge on the mock editor

Confirmed KalGateway shape, from Kalmantic/KalGateway `docs/proxy.md` and `docs/quickstart.md`:
- Docker API base `http://127.0.0.1:8080/v1`
- Source-build proxy `http://127.0.0.1:8000` plus `/v1/chat/completions`
- No public hosted KalGateway chat URL was confirmed
- Kalvin MCP is `https://kalvin.kalmantic.com/mcp`, which is not a chat endpoint

Acceptance:
- `cargo test --test editor_provider` passes
- `kalws scan --agent --editor-provider kalvin --dry-run` runs local tools
- `kalws surge --editor-provider kalvin --goal ...` uses the mock editor when env is unset
- README says the Kalvin base URL is configurable and does not invent a hosted chat URL

## 5. `kalws mcp`

Work:
- Stdio MCP server
- Tools: `scan`, `surge`, `check`
- Human output goes to stderr so stdout stays JSON-RPC

Acceptance:
- `cargo test --test mcp_protocol` passes
- Real stdio run of `initialize` and `tools/list` returns those three tools
- A real `tools/call` of `scan` on Qwen2.5-0.5B writes a map

## 6. Verify loop

Work:
- Add `cargo xtask verify`
- It runs build, `clippy -D warnings`, all tests, and a fast E2E smoke:
  scan -> surge mock editor -> check -> revert with a bit-exact hash check

Acceptance:
- `cargo xtask verify` exits 0
- The smoke run uses Qwen2.5-0.5B and prints the original and reverted hashes
- Verify passes before every push

## 7. Agent docs and README

Work:
- `CLAUDE.md` and `AGENTS.md` with conventions, commands, and mistakes already hit
- README covers real usage, Kalvin, MCP, licenses, and measured results

Acceptance:
- Both agent docs exist and name the verify command
- README has no stub or TODO language for scan, surge, or check
- README numbers match the inspected runs

## 8. Commits

Work:
- Small commits on `main`
- Each commit builds and tests
- Push only after `cargo xtask verify` passes

Acceptance:
- `git log` shows the new commits
- `origin/main` matches local `main` after the push
