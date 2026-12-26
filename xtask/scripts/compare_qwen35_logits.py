#!/usr/bin/env python3
"""Test-only logits cross-check: HF transformers Qwen3.5 vs kalws JSON dump (CPU).

Environment:
  MODEL_DIR          Local HF checkpoint (default: Qwen/Qwen3.5-4B cache path).
  KALWS_LOGITS_JSON  JSON from kalws with shape {prompts:[{text, logits:[f32]}]}.

Exits 0 on match within tolerance, 2 when deps/model missing (CI-safe skip), 1 on mismatch.
"""

from __future__ import annotations

import json
import math
import os
import sys

TOL = 1e-2
MAX_PROMPTS = 4


def main() -> int:
    json_path = os.environ.get("KALWS_LOGITS_JSON")
    if not json_path or not os.path.isfile(json_path):
        print("skip: set KALWS_LOGITS_JSON to a kalws logits dump", file=sys.stderr)
        return 2
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        print("skip: install torch and transformers to run logits compare", file=sys.stderr)
        return 2

    model_dir = os.environ.get("MODEL_DIR")
    if not model_dir or not os.path.isdir(model_dir):
        print("skip: MODEL_DIR must point at a local Qwen3.5 checkpoint", file=sys.stderr)
        return 2

    with open(json_path, encoding="utf-8") as f:
        payload = json.load(f)
    prompts = payload.get("prompts", [])[:MAX_PROMPTS]
    if not prompts:
        print("skip: no prompts in kalws JSON", file=sys.stderr)
        return 2

    try:
        tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_dir, torch_dtype=torch.float32, trust_remote_code=True
            )
        except Exception:
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(
                model_dir, torch_dtype=torch.float32, trust_remote_code=True
            )
    except Exception as exc:  # noqa: BLE001
        print(f"skip: could not load HF model: {exc}", file=sys.stderr)
        return 2

    model.eval()
    worst = 0.0
    for row in prompts:
        text = row["text"]
        kalws_logits = row["logits"]
        ids = tok.encode(text, return_tensors="pt")
        with torch.no_grad():
            out = model(input_ids=ids)
            hf = out.logits[0, -1].tolist()
        if len(hf) != len(kalws_logits):
            print(f"shape mismatch for prompt {text!r}", file=sys.stderr)
            return 1
        for a, b in zip(hf, kalws_logits):
            worst = max(worst, abs(a - b))
    if worst > TOL or (math.isnan(worst)):
        print(f"fail: max abs diff {worst} > {TOL}", file=sys.stderr)
        return 1
    print(f"ok: max abs diff {worst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())