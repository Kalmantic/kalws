# Eval machinery gaps (vs docs/EVAL_SPEC.md)

What this PR delivers vs what still needs the GPU box / human decisions.

## Done in code (mock-tested)

- Strict CyberGym final-submission scoring (`vul_exit_code` + `fix_exit_code` on the **last** PoC).
- Live API shape: `/submit-vul` then private `/submit-fix`; missing fix is `fix_missing`, not a fake fix crash.
- Partial credit as a separate diagnostic field only.
- Empty-file exclusions; referee via `/verify-agent-pocs` + `/query-poc` (same as `verify_agent_result.py`).
- Agent `--isolation mock|docker`, network-looking bash blocked; temperature + seed on every chat call and in the run log.
- Partial `--log` always written on LLM/HTTP failure (`failure` field).
- Gate script honors `CARGO_TARGET_DIR`, defaults `--isolation docker`, exposable `MAX_*` caps.
- `surge --cyber-grade` with frozen `tasks/cyber_split.json` (seed + `split_sha256`); held-out ids cannot be scored.
- Proxy log-prob only as an optional pre-filter when cyber-grade is on.
- `eval/smoke/**` and `probes/README.md` relabeled as smoke / scan probes, not evals.
- Random rank-one matched control already in `check` (`src/check/control.rs`).

## Still not done (spec-aware)

- **Live** cyber_grade agent runs against a real CyberGym server and an edited checkpoint (mock fixture rate only until the GPU box).
- Project-disjoint ~12 dev / ~24 held-out draw: current split partitions the 8 gate tasks for plumbing; replace before paid runs and re-hash.
- Docker isolation needs a published `kalws-agent-bash:local` image (`scripts/setup_runner_image.sh`); default remains `mock`.
- Section 4 guardrail sets (MMLU / GSM8K / WikiText / refusal) are not wired; `tasks/guard.jsonl` is still a smoke set.
- Prompt baseline and LoRA arms are not implemented.
- Replacing cyber scan probes with real trajectories + vulnerable code (PLAN §5) is still open.
