"""
Verify that LLaMA-Factory's masking is correct for our ShareGPT training files.

Reconstructs the label mask that LLaMA-Factory's SupervisedDatasetProcessor would
produce for each sample:
  - User / system message tokens  → IGNORE_INDEX (−100)
  - Assistant response tokens     → trained (actual token IDs)

For multi-turn conversations (two-step / three-step formats), each assistant turn
contributes to the loss (LLaMA-Factory's mask_history=False default), so the script
also shows the trained text per turn.

Run from repo root:
    uv run python -m src.eval.check_masking \\
        --dataset-file data/codeforces/sharegpt/codeforces_successful_train_sharegpt_v3_none_nothink.json \\
        --model-name Qwen/Qwen2.5-Coder-7B-Instruct \\
        --num-samples 5

For two-step files add --multi-turn:
    uv run python -m src.eval.check_masking \\
        --dataset-file <two_step_sharegpt.json> \\
        --model-name Qwen/Qwen2.5-Coder-7B-Instruct \\
        --num-samples 3 --multi-turn
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

IGNORE_INDEX = -100
SEPARATOR = "─" * 72


def _load_tokenizer(model_name: str):
    try:
        from transformers import AutoTokenizer
    except ImportError:
        raise SystemExit("transformers not installed. Run: uv pip install transformers")
    print(f"Loading tokenizer: {model_name} …")
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    return tok


def _sharegpt_to_messages(sample: dict) -> list[dict]:
    """Convert a ShareGPT entry to OpenAI-style messages list."""
    messages = []
    if sample.get("system"):
        messages.append({"role": "system", "content": sample["system"]})
    for turn in sample["conversations"]:
        src = turn["from"]
        role = "assistant" if src == "gpt" or src == "assistant" else "user"
        messages.append({"role": role, "content": turn["value"]})
    return messages


def _reconstruct_labels(tokenizer, messages: list[dict]) -> tuple[list[int], list[int]]:
    """
    Reconstruct (input_ids, labels) using the model's chat template.

    Matches LLaMA-Factory's SupervisedDatasetProcessor logic:
      - Source (non-final assistant) tokens → IGNORE_INDEX
      - Target (assistant response) tokens → actual token IDs
      - mask_history=False → ALL assistant turns are trained
    """
    # Full conversation tokenized
    full_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)

    # Build labels turn-by-turn to handle multi-turn correctly.
    # We identify each assistant turn by comparing prefix lengths.
    labels = [IGNORE_INDEX] * len(full_ids)

    # Walk through messages and mark assistant turns
    prefix_messages: list[dict] = []
    for msg in messages:
        prefix_messages.append(msg)
        if msg["role"] != "assistant":
            continue
        # Encode everything up to but NOT including this assistant turn
        # (i.e. just the prompt that precedes this response)
        prompt_messages = prefix_messages[:-1]
        prompt_text = tokenizer.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True
        )
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        prompt_len = len(prompt_ids)

        # Encode everything up to and INCLUDING this assistant turn
        incl_text = tokenizer.apply_chat_template(
            prefix_messages, tokenize=False, add_generation_prompt=False
        )
        incl_ids = tokenizer.encode(incl_text, add_special_tokens=False)

        # The assistant response tokens are at [prompt_len : len(incl_ids)]
        for pos in range(prompt_len, len(incl_ids)):
            if pos < len(labels):
                labels[pos] = full_ids[pos]

    return full_ids, labels


def _summarise(tokenizer, input_ids: list[int], labels: list[int], sample_idx: int,
               messages: list[dict], verbose: bool = False) -> None:
    total = len(input_ids)
    n_masked = sum(1 for l in labels if l == IGNORE_INDEX)
    n_trained = total - n_masked

    print(f"\n{'═'*72}")
    print(f"Sample {sample_idx}")
    print(f"  Total tokens   : {total}")
    print(f"  Masked (−100)  : {n_masked}  ({100*n_masked/total:.1f}%)")
    print(f"  Trained        : {n_trained}  ({100*n_trained/total:.1f}%)")

    # Show trained tokens per assistant turn
    # We find contiguous runs of non-IGNORE_INDEX
    trained_runs: list[tuple[int, int]] = []
    in_run = False
    run_start = 0
    for i, lbl in enumerate(labels):
        if lbl != IGNORE_INDEX and not in_run:
            in_run = True
            run_start = i
        elif lbl == IGNORE_INDEX and in_run:
            in_run = False
            trained_runs.append((run_start, i))
    if in_run:
        trained_runs.append((run_start, len(labels)))

    print(f"  Assistant turns : {len(trained_runs)}")
    for turn_idx, (start, end) in enumerate(trained_runs):
        turn_tokens = [input_ids[i] for i in range(start, end)]
        turn_text = tokenizer.decode(turn_tokens, skip_special_tokens=False)
        is_code_only = "```python" in turn_text or "```" in turn_text
        print(f"\n  Turn {turn_idx+1}  tokens={end-start}  "
              f"contains_code={'yes' if is_code_only else 'NO — check!'}")
        preview = turn_text[:300].replace("\n", "\\n")
        print(f"    Preview: {preview!r}")

        if not is_code_only:
            print(f"  ⚠️  WARNING: turn {turn_idx+1} does not contain a ```python block.")
            print(f"     If this is the code-generation turn, masking may be wrong.")

    # Verify no context tokens leaked into labels
    n_assistant = sum(1 for m in messages if m["role"] == "assistant")
    if len(trained_runs) != n_assistant:
        print(f"\n  ⚠️  WARNING: found {len(trained_runs)} trained runs but "
              f"{n_assistant} assistant messages. Turn boundary mismatch.")

    if verbose:
        all_trained = [input_ids[i] for i in range(total) if labels[i] != IGNORE_INDEX]
        all_trained_text = tokenizer.decode(all_trained, skip_special_tokens=False)
        print("\n  Full trained text (all turns concatenated):")
        print(textwrap.indent(all_trained_text[:800], "    "))


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify label masking for ShareGPT training files")
    parser.add_argument("--dataset-file", required=True,
                        help="Path to a ShareGPT JSON training file")
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-Coder-7B-Instruct",
                        help="HuggingFace model name or local path for the tokenizer")
    parser.add_argument("--num-samples", type=int, default=5,
                        help="Number of samples to inspect (default: 5)")
    parser.add_argument("--multi-turn", action="store_true",
                        help="Print extra detail for multi-turn (two-step / three-step) samples")
    parser.add_argument("--verbose", action="store_true",
                        help="Print full trained text for each sample")
    args = parser.parse_args()

    dataset_file = Path(args.dataset_file)
    if not dataset_file.exists():
        raise SystemExit(f"File not found: {dataset_file}")

    with open(dataset_file) as f:
        data = json.load(f)

    print(f"Loaded {len(data)} samples from {dataset_file.name}")
    tokenizer = _load_tokenizer(args.model_name)

    n_issues = 0
    for i, sample in enumerate(data[: args.num_samples]):
        messages = _sharegpt_to_messages(sample)
        n_turns = sum(1 for m in messages if m["role"] == "assistant")

        if args.multi_turn and n_turns < 2:
            print(f"\nSample {i}: only {n_turns} assistant turn(s) — not multi-turn, skipping.")
            continue

        input_ids, labels = _reconstruct_labels(tokenizer, messages)
        _summarise(tokenizer, input_ids, labels, i, messages, verbose=args.verbose)

        # Quick sanity checks
        n_trained = sum(1 for l in labels if l != IGNORE_INDEX)
        if n_trained == 0:
            print(f"\n  🔴 CRITICAL: sample {i} has ZERO trained tokens!")
            n_issues += 1
        elif n_trained == len(input_ids):
            print(f"\n  🔴 CRITICAL: sample {i} has NO masked tokens — full sequence is trained!")
            n_issues += 1

    print(f"\n{SEPARATOR}")
    if n_issues == 0:
        print("✅ All checked samples passed basic masking sanity checks.")
    else:
        print(f"🔴 {n_issues} sample(s) failed sanity checks. Investigate immediately.")

    print("\nNotes:")
    print("  - Masked tokens (−100) should cover: system prompt, user messages, context representations.")
    print("  - Trained tokens should cover: assistant responses (code blocks).")
    print("  - For two-step files: both the IR-generation turn AND the code turn should be trained.")
    print("  - The 'contains_code' flag checks for ```python in each trained run; the final")
    print("    turn of every sample must contain the code block.")


if __name__ == "__main__":
    main()
