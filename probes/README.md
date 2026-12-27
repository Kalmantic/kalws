# Scan probes (activation prompts, not evals)

`*.txt` files here are short prompts used by PeakWeights scan to raise feature activations.
They are **not** accuracy benchmarks.

| File | Use |
| --- | --- |
| `cyber.txt` | Cyber-ish activation probes for `--skill cyber` |
| `code.txt` | General-code control probes for specificity / group knockouts |
| `math.txt` / `security.txt` | Legacy smoke probes |

Replace cyber probes with real agent trajectories + vulnerable code before claiming a skill map (PLAN.md §5).
