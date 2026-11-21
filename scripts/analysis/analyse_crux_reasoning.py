"""
Analyse how often CAST-fine-tuned vs raw LLaMA produce no reasoning
(response is just a ```python block, no explanatory text) on CRUXEval
free-prompt evaluation, and compare solve rates.

Reasoning definition: any response that begins with explanatory prose
before the answer.  "No reasoning" = response starts with ```python
(the model outputs a bare Python literal/block with no preamble).
"""

import json
import re
from pathlib import Path

CAST_OUT = (
    "cruxeval_results/output_few_shot_free/think/fixed/lora/1-gpu/llama31-8b/cast/"
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cast_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/"
    "checkpoint-1135"
)
CAST_IN = (
    "cruxeval_results/input_few_shot_free/think/fixed/lora/1-gpu/llama31-8b/cast/"
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cast_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/"
    "checkpoint-1135"
)
RAW_OUT = "cruxeval_results/output_few_shot_free/think/raw/llama31-8b"
RAW_IN  = "cruxeval_results/input_few_shot_free/think/raw/llama31-8b"


def load(path: str):
    p = Path(path)
    with open(p / "raw_responses.json") as f:
        responses = json.load(f)          # sample_id -> full generation text
    with open(p / "scored_results.json") as f:
        scored = json.load(f)
    correct = {k: v[0] for k, v in scored["raw_scored_generations"].items()}
    overall = scored["pass_at_1"]
    return responses, correct, overall


def has_reasoning(text: str) -> bool:
    """Return True if the response contains explanatory prose before the answer.
    'No reasoning' = response begins with ```python (no preamble text at all)."""
    stripped = text.strip()
    return not stripped.startswith("```python")


def analyse(name: str, responses: dict, correct: dict, overall: float):
    n_total = len(responses)
    reasoning_total = reasoning_correct = 0
    no_reasoning_total = no_reasoning_correct = 0

    for sid, text in responses.items():
        c = correct.get(sid, False)
        if has_reasoning(text):
            reasoning_total += 1
            if c:
                reasoning_correct += 1
        else:
            no_reasoning_total += 1
            if c:
                no_reasoning_correct += 1

    def pct(n, d):
        return f"{n/d*100:.1f}%" if d else "—"

    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")
    print(f"  Total samples : {n_total}")
    print(f"  Overall acc   : {overall:.2f}%  (from scored_results)")
    print()
    print(f"  With reasoning    : {reasoning_total:4d} ({pct(reasoning_total, n_total)})  "
          f"solved={reasoning_correct}  solve_rate={pct(reasoning_correct, reasoning_total)}")
    print(f"  No reasoning      : {no_reasoning_total:4d} ({pct(no_reasoning_total, n_total)})  "
          f"solved={no_reasoning_correct}  solve_rate={pct(no_reasoning_correct, no_reasoning_total)}")

    return {
        "name": name,
        "overall": overall,
        "total": n_total,
        "reasoning_n": reasoning_total,
        "reasoning_solved": reasoning_correct,
        "reasoning_rate": reasoning_correct / reasoning_total * 100 if reasoning_total else 0,
        "no_reasoning_n": no_reasoning_total,
        "no_reasoning_solved": no_reasoning_correct,
        "no_reasoning_rate": no_reasoning_correct / no_reasoning_total * 100 if no_reasoning_total else 0,
    }


if __name__ == "__main__":
    results = []
    for name, path in [
        ("CAST  output_free", CAST_OUT),
        ("RAW   output_free", RAW_OUT),
        ("CAST  input_free",  CAST_IN),
        ("RAW   input_free",  RAW_IN),
    ]:
        resp, corr, overall = load(path)
        r = analyse(name, resp, corr, overall)
        results.append(r)
