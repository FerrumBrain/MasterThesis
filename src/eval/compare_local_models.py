"""
Load two models locally and compare them step-by-step on a single Codeforces problem:
  1. tokenized input ids
  2. raw generated ids
  3. new token ids (input stripped)
  4. decoded response

Set breakpoints after each labeled section to inspect intermediate values.
"""

import os
import gc

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils import load_prompt, format_problem_statement, replace_non_ascii

# ── Constants ─────────────────────────────────────────────────────────────────

BASE_MODEL_PATH      = "Qwen/Qwen2.5-Coder-7B-Instruct"
FINETUNED_MODEL_PATH = os.getenv("THESIS_FINETUNED_MODEL_PATH", "qwen-ft")

REASONING_TYPE = "NONE"
ADD_NO_THINK   = True
PROMPT_PATH    = f"prompts/codeforces/codeforces/prompt_{REASONING_TYPE}_reasoning.yaml"

MAX_NEW_TOKENS_START = 256
MAX_NEW_TOKENS_LIMIT = 8192


# ── Prompt ────────────────────────────────────────────────────────────────────

def build_chat_text(system_prompt: str, user_prompt: str, tokenizer) -> str:
    messages = [
        {"role": "system",  "content": system_prompt},
        {"role": "user",    "content": user_prompt},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


# ── Per-model inference ───────────────────────────────────────────────────────

def run_model(label: str, model_path: str, chat_text: str):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"  {model_path}")
    print(f"{'='*60}")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.float16, low_cpu_mem_usage=True
    )
    model.eval()
    print(f"  device=cpu  dtype={next(model.parameters()).dtype}")

    # ── Step 1: tokenized input ───────────────────────────────────────────────
    model_inputs = tokenizer([chat_text], return_tensors="pt")
    input_ids = model_inputs.input_ids          # breakpoint here to inspect
    print(f"\n[1] input_ids  shape={input_ids.shape}  dtype={input_ids.dtype}")
    print(f"    first 20 tokens: {input_ids[0, :20].tolist()}")
    print(f"    last  20 tokens: {input_ids[0, -20:].tolist()}")

    # ── Step 2: generate (retry with doubled budget until EOS is produced) ────
    eos_id = tokenizer.eos_token_id
    max_new_tokens = MAX_NEW_TOKENS_START
    while True:
        with torch.no_grad():
            full_ids = model.generate(**model_inputs, max_new_tokens=max_new_tokens)
        finished = int(full_ids[0, -1]) == eos_id
        print(f"\n[2] full_ids   shape={full_ids.shape}  max_new_tokens={max_new_tokens}  finished={finished}")
        if finished or max_new_tokens >= MAX_NEW_TOKENS_LIMIT:
            break
        max_new_tokens = min(max_new_tokens * 2, MAX_NEW_TOKENS_LIMIT)
        print(f"    EOS not reached, retrying with max_new_tokens={max_new_tokens}...")

    # ── Step 3: new tokens only ───────────────────────────────────────────────
    new_ids = full_ids[0, input_ids.shape[1]:]  # breakpoint here to inspect
    print(f"\n[3] new_ids    shape={new_ids.shape}")
    print(f"    first 20: {new_ids[:20].tolist()}")

    # ── Step 4: decoded response ──────────────────────────────────────────────
    response = tokenizer.decode(new_ids, skip_special_tokens=True)
    print(f"\n[4] response:\n{response}")          # breakpoint here to inspect

    # ── Step 5: token-by-token view ───────────────────────────────────────────
    token_list = [(int(tid), tokenizer.decode([tid])) for tid in new_ids]
    print(f"\n[5] tokens (id → repr):")
    print("  first 10:")
    for tid, text in token_list[:10]:
        print(f"    {tid:6d}  {text!r}")
    print("  last 10:")
    for tid, text in token_list[-10:]:
        print(f"    {tid:6d}  {text!r}")

    del model
    gc.collect()

    return new_ids, response


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ds = load_dataset("open-r1/codeforces", "verifiable", split="train")
    sample = ds.filter(lambda x: x["description"] == (
        "You are given array consisting of n integers. Your task is to find the maximum length "
        "of an increasing subarray of the given array.\n\nA subarray is the sequence of consecutive "
        "elements of the array. Subarray is called increasing if each element of this subarray "
        "strictly greater than previous."
    ))[0]

    prompt_config = load_prompt(PROMPT_PATH)
    system_prompt             = prompt_config["system_prompt"].strip()
    user_prompt_template      = prompt_config["user_prompt"]
    problem_statement_template = prompt_config["problem_statement"]

    user_prompt = replace_non_ascii(
        user_prompt_template.format(
            problem_statement=format_problem_statement(sample, problem_statement_template)
        ).strip()
    )
    if ADD_NO_THINK:
        user_prompt += " /no_think"

    print(f"Problem: {sample.get('id')}")
    print(f"User prompt:\n{user_prompt}\n")

    # Build chat text once using the base tokenizer (same template for both models)
    base_tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH)
    chat_text = build_chat_text(system_prompt, user_prompt, base_tokenizer)
    print(f"Chat text (first 500 chars):\n{chat_text[:500]}\n")

    new_ids_base,      response_base      = run_model("BASE",      BASE_MODEL_PATH,      chat_text)
    new_ids_finetuned, response_finetuned = run_model("FINETUNED", FINETUNED_MODEL_PATH, chat_text)

    # ── Token-level comparison ────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  TOKEN COMPARISON")
    print(f"{'='*60}")
    n_compare = 15
    print(f"\nFirst {n_compare} generated tokens:")
    print(f"  {'idx':>4}  {'base_id':>8}  {'base_text':20}  {'ft_id':>8}  {'ft_text':20}  match")
    tokenizer_ref = AutoTokenizer.from_pretrained(BASE_MODEL_PATH)
    for i in range(n_compare):
        b_id   = int(new_ids_base[i])   if i < len(new_ids_base)      else None
        ft_id  = int(new_ids_finetuned[i]) if i < len(new_ids_finetuned) else None
        b_txt  = tokenizer_ref.decode([b_id])  if b_id  is not None else "—"
        ft_txt = tokenizer_ref.decode([ft_id]) if ft_id is not None else "—"
        match  = "✓" if b_id == ft_id else "✗"
        print(f"  {i:>4}  {str(b_id):>8}  {b_txt!r:20}  {str(ft_id):>8}  {ft_txt!r:20}  {match}")

    print(f"\nLast {n_compare} generated tokens (base has {len(new_ids_base)}, ft has {len(new_ids_finetuned)}):")
    print(f"  {'idx':>4}  {'base_id':>8}  {'base_text':20}  {'ft_id':>8}  {'ft_text':20}  match")
    for i in range(1, n_compare + 1):
        b_id   = int(new_ids_base[-i])      if i <= len(new_ids_base)      else None
        ft_id  = int(new_ids_finetuned[-i]) if i <= len(new_ids_finetuned) else None
        b_txt  = tokenizer_ref.decode([b_id])  if b_id  is not None else "—"
        ft_txt = tokenizer_ref.decode([ft_id]) if ft_id is not None else "—"
        match  = "✓" if b_id == ft_id else "✗"
        print(f"  {-i:>4}  {str(b_id):>8}  {b_txt!r:20}  {str(ft_id):>8}  {ft_txt!r:20}  {match}")
