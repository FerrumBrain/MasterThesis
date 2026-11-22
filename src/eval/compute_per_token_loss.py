"""
Compute per-token cross-entropy loss on code tokens for deployed models.

Uses vLLM's completions endpoint with echo=True + logprobs=1 to score a known
reference completion (the training-target code) under a deployed model.  The
resulting average negative log-probability is a proxy for cross-entropy loss on
code tokens and can be compared across models trained with / without context.

For two-step training files the script separates representation-generation tokens
(first assistant turn) from code-generation tokens (last assistant turn).

Requirements:
  - A running vLLM / LiteLLM deployment (set LITELLM_KEY in .env)
  - The Qwen tokenizer (for splitting prompt vs completion boundaries)

Run from repo root:
    uv run python -m src.eval.compute_per_token_loss \\
        --model-name <model> \\
        --sharegpt-file data/codeforces/sharegpt_v2/<file>.json \\
        --num-samples 100 \\
        --output reports/per_token_loss_<tag>.json

The output JSON contains per-sample NLL values and a summary table printed to stdout.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
MODEL_PREFIX = os.getenv("THESIS_MODEL_PREFIX", "")


load_dotenv()

BASE_URL = os.getenv("THESIS_BASE_URL", "http://localhost:8000/v1")
NAMESPACE = "mtl"
MAX_RETRIES = 3
BACKOFF = 2.0


def _get_client():
    try:
        from openai import OpenAI
    except ImportError:
        raise SystemExit("openai package not installed. Run: uv pip install openai")
    api_key = os.environ.get("LITELLM_KEY", "dummy")
    return OpenAI(api_key=api_key, base_url=BASE_URL)


def _get_tokenizer(model_name: str):
    try:
        from transformers import AutoTokenizer
    except ImportError:
        raise SystemExit("transformers not installed. Run: uv pip install transformers")
    return AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)


def _sharegpt_to_messages(sample: dict) -> list[dict]:
    messages = []
    if sample.get("system"):
        messages.append({"role": "system", "content": sample["system"]})
    for turn in sample["conversations"]:
        src = turn["from"]
        role = "assistant" if src in ("gpt", "assistant") else "user"
        messages.append({"role": role, "content": turn["value"]})
    return messages


def _build_prompt_and_completion(tokenizer, messages: list[dict]) -> tuple[str, str, list[str]]:
    """
    Split the conversation into (prompt_text, last_completion_text, all_completions).

    prompt_text         : everything up to and including the last user turn
    last_completion_text: the final assistant turn (the code)
    all_completions     : list of assistant turn texts in order (for multi-turn)
    """
    assistant_turns = [m["content"] for m in messages if m["role"] == "assistant"]
    prompt_messages = [m for m in messages if not (m["role"] == "assistant"
                                                    and m["content"] == messages[-1]["content"])]

    # Build prompt string using the chat template
    # For multi-turn: keep all messages except the very last assistant response
    non_last_assistant_count = len(assistant_turns) - 1
    kept_messages = []
    asst_count = 0
    for m in messages:
        if m["role"] == "assistant":
            if asst_count < non_last_assistant_count:
                kept_messages.append(m)
                asst_count += 1
            # skip the last assistant turn
        else:
            kept_messages.append(m)

    prompt_text = tokenizer.apply_chat_template(
        kept_messages, tokenize=False, add_generation_prompt=True
    )
    last_completion = assistant_turns[-1]
    return prompt_text, last_completion, assistant_turns


def _score_completion(
    client,
    model_name: str,
    prompt_text: str,
    completion_text: str,
    tokenizer,
) -> Optional[dict]:
    """
    Score completion_text under the model using the completions endpoint with echo=True.

    Returns dict with:
        nll_per_token   : average negative log-likelihood per completion token
        n_tokens        : number of completion tokens scored
        token_logprobs  : list of (token_str, logprob) for each completion token
    """
    full_text = prompt_text + completion_text

    # Tokenise to find the boundary index
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    completion_start = len(prompt_ids)
    n_completion_tokens = len(full_ids) - completion_start

    if n_completion_tokens <= 0:
        return None

    for attempt in range(MAX_RETRIES):
        try:
            resp = client.completions.create(
                model=model_name,
                prompt=full_text,
                max_tokens=0,
                echo=True,
                logprobs=1,
            )
            break
        except Exception as exc:
            if attempt < MAX_RETRIES - 1:
                print(f"  Retry {attempt+1}/{MAX_RETRIES} after error: {exc}")
                time.sleep(BACKOFF * (2 ** attempt))
            else:
                print(f"  Failed after {MAX_RETRIES} attempts: {exc}")
                return None

    # Extract logprobs for the completion portion
    lp_obj = resp.choices[0].logprobs
    if lp_obj is None or not lp_obj.token_logprobs:
        return None

    all_logprobs = lp_obj.token_logprobs  # one per token in full_text
    all_tokens = lp_obj.tokens

    completion_logprobs = all_logprobs[completion_start:]
    completion_tokens = all_tokens[completion_start:] if all_tokens else []

    # Filter None values (first token of prompt has no logprob)
    valid_lps = [lp for lp in completion_logprobs if lp is not None]
    if not valid_lps:
        return None

    avg_nll = -sum(valid_lps) / len(valid_lps)
    token_pairs = list(zip(completion_tokens, completion_logprobs))

    return {
        "nll_per_token": avg_nll,
        "n_tokens": len(valid_lps),
        "token_logprobs": [(t, lp) for t, lp in token_pairs if lp is not None],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute per-token NLL on code tokens for deployed vLLM models"
    )
    parser.add_argument("--model-name", required=True,
                        help="Deployed model name (without namespace prefix, e.g. llama31-sft-cast)")
    parser.add_argument("--sharegpt-file", required=True,
                        help="Path to a ShareGPT JSON file (training or validation)")
    parser.add_argument("--num-samples", type=int, default=100,
                        help="Number of samples to score (default: 100)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for sampling (default: 42)")
    parser.add_argument("--output", default=None,
                        help="Path to write per-sample JSON results")
    parser.add_argument("--tokenizer-name", default="Qwen/Qwen2.5-Coder-7B-Instruct",
                        help="HuggingFace tokenizer for prompt/completion boundary detection")
    parser.add_argument("--namespace", default=NAMESPACE,
                        help=f"LiteLLM namespace prefix (default: {NAMESPACE})")
    args = parser.parse_args()

    model_full_name = f"{args.namespace}/{MODEL_PREFIX}{args.model_name}"

    sharegpt_path = Path(args.sharegpt_file)
    if not sharegpt_path.exists():
        raise SystemExit(f"File not found: {sharegpt_path}")

    print(f"Loading {sharegpt_path.name} …")
    with open(sharegpt_path) as f:
        data = json.load(f)

    # Sample
    import random
    rng = random.Random(args.seed)
    if args.num_samples < len(data):
        samples = rng.sample(data, args.num_samples)
    else:
        samples = data
    print(f"Scoring {len(samples)} samples with model '{model_full_name}' …")

    client = _get_client()
    tokenizer = _get_tokenizer(args.tokenizer_name)

    results = []
    code_nlls: list[float] = []
    rep_nlls: list[float] = []   # for two-step: representation turn NLL

    from tqdm import tqdm
    for i, sample in enumerate(tqdm(samples, desc="Scoring")):
        messages = _sharegpt_to_messages(sample)
        prompt_text, last_completion, all_completions = _build_prompt_and_completion(
            tokenizer, messages
        )

        # Score the last (code) turn
        code_result = _score_completion(client, model_full_name, prompt_text,
                                         last_completion, tokenizer)

        entry: dict = {"sample_idx": i, "n_turns": len(all_completions)}

        if code_result is not None:
            entry["code_nll"] = code_result["nll_per_token"]
            entry["code_n_tokens"] = code_result["n_tokens"]
            code_nlls.append(code_result["nll_per_token"])
        else:
            entry["code_nll"] = None
            entry["code_n_tokens"] = 0
            print(f"  Sample {i}: failed to score code turn")

        # For multi-turn: also score the first assistant (representation) turn
        if len(all_completions) >= 2:
            # Build prompt up to just before the first assistant turn
            non_asst_messages = [m for m in messages if m["role"] != "assistant"]
            # Actually we need the messages up to the first user turn only
            first_asst_idx = next(
                (j for j, m in enumerate(messages) if m["role"] == "assistant"), None
            )
            if first_asst_idx is not None:
                prompt_before_rep = tokenizer.apply_chat_template(
                    messages[:first_asst_idx], tokenize=False, add_generation_prompt=True
                )
                rep_result = _score_completion(
                    client, model_full_name, prompt_before_rep,
                    all_completions[0], tokenizer
                )
                if rep_result is not None:
                    entry["rep_nll"] = rep_result["nll_per_token"]
                    entry["rep_n_tokens"] = rep_result["n_tokens"]
                    rep_nlls.append(rep_result["nll_per_token"])
                else:
                    entry["rep_nll"] = None
                    entry["rep_n_tokens"] = 0

        results.append(entry)

    # Summary
    print("\n" + "=" * 60)
    print(f"Model:  {model_full_name}")
    print(f"File:   {sharegpt_path.name}")
    print(f"N:      {len(code_nlls)} successfully scored samples")
    if code_nlls:
        print(f"\nCode-token NLL:")
        print(f"  Mean   : {statistics.mean(code_nlls):.4f}")
        print(f"  Median : {statistics.median(code_nlls):.4f}")
        print(f"  Stdev  : {statistics.stdev(code_nlls):.4f}" if len(code_nlls) > 1 else "")
        print(f"  Min    : {min(code_nlls):.4f}")
        print(f"  Max    : {max(code_nlls):.4f}")
    if rep_nlls:
        print(f"\nRepresentation-turn NLL (two-step, first assistant turn):")
        print(f"  Mean   : {statistics.mean(rep_nlls):.4f}")
        print(f"  Median : {statistics.median(rep_nlls):.4f}")
    print("=" * 60)

    output_data = {
        "model": model_full_name,
        "file": str(sharegpt_path),
        "n_scored": len(code_nlls),
        "code_nll_mean": statistics.mean(code_nlls) if code_nlls else None,
        "code_nll_median": statistics.median(code_nlls) if code_nlls else None,
        "rep_nll_mean": statistics.mean(rep_nlls) if rep_nlls else None,
        "samples": results,
    }

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(output_data, f, indent=2)
        print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
