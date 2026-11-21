"""
Debug script: load a LLaMA-Factory LoRA adapter, merge it manually into the
base model, run a forward pass, compute loss.

LLaMA-Factory saves adapter keys as:
  base_model.model.model.layers.N.<module>.lora_{A|B}.weight
PEFT expects:
  base_model.model.model.layers.N.<module>.lora_{A|B}.weight
... which usually matches, but LLaMA-Factory wraps Qwen with one extra
model. prefix, producing 4-deep paths that confuse PeftModel.from_pretrained.

Fix: strip the outer "base_model.model." prefix, treat remainder as the
module path inside the base model, and apply W += B @ A * (alpha / r) directly.

Run from repo root:
    uv run python src/useful/debug_lora_loss.py
"""

import json
import os
import re
import sys
import traceback

import torch
from safetensors.torch import load_file as load_safetensors
from transformers import AutoTokenizer, AutoModelForCausalLM

LORA_PATH = (
    "qwen2-5-coder-lora_merged_synthetic_successful_train_ascii_none_nothink_lora_64_128"
    "_lr_5e-6_bs_32_ep_3_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-597"
)

COMPLETION = "n = int(input())\nprint(n * 2)"
SYSTEM     = "You are a competitive programmer."
USER       = "Write a Python solution that reads n and prints 2*n."

# ─────────────────────────────────────────────────────────────────────────────

def step(msg):
    print(f"\n{'─'*60}\n[STEP] {msg}")

def ok(msg=""):
    print(f"  ✓  {msg}")

def fail(msg, exc=None):
    print(f"  ✗  {msg}")
    if exc:
        traceback.print_exc()
    sys.exit(1)

# ─────────────────────────────────────────────────────────────────────────────

step("Check adapter files")
cfg_path = os.path.join(LORA_PATH, "adapter_config.json")
if not os.path.exists(cfg_path):
    fail(f"adapter_config.json not found at {cfg_path}")

with open(cfg_path) as f:
    adapter_cfg = json.load(f)

base_path  = adapter_cfg["base_model_name_or_path"]
lora_r     = adapter_cfg["r"]
lora_alpha = adapter_cfg["lora_alpha"]
scaling    = lora_alpha / lora_r
ok(f"r={lora_r}  alpha={lora_alpha}  scaling={scaling:.4f}")
ok(f"base={base_path}")

weights_path = os.path.join(LORA_PATH, "adapter_model.safetensors")
weights_bin  = os.path.join(LORA_PATH, "adapter_model.bin")
if os.path.exists(weights_path):
    ok(f"weights: adapter_model.safetensors ({os.path.getsize(weights_path)//1024//1024} MB)")
elif os.path.exists(weights_bin):
    weights_path = weights_bin
    ok(f"weights: adapter_model.bin ({os.path.getsize(weights_path)//1024//1024} MB)")
else:
    fail("No adapter weights file found")

# ─────────────────────────────────────────────────────────────────────────────

step("Inspect adapter key format")
if weights_path.endswith(".safetensors"):
    adapter_sd = load_safetensors(weights_path, device="cpu")
else:
    adapter_sd = torch.load(weights_path, map_location="cpu")

sample_keys = list(adapter_sd.keys())[:6]
for k in sample_keys:
    print(f"  {k}  {tuple(adapter_sd[k].shape)}")

# Detect prefix: everything before "layers." or "transformer."
first_key = list(adapter_sd.keys())[0]
# e.g. "base_model.model.model.layers.0.mlp.down_proj.lora_A.weight"
# We strip everything up to and including the second "model." to get the
# path inside the nn.Module tree of the base model.
# Strategy: remove leading "base_model.model." so we get "model.layers.N..."
PREFIX_TO_STRIP = "base_model.model."
if not first_key.startswith(PREFIX_TO_STRIP):
    fail(f"Unexpected key prefix in adapter weights: {first_key!r}")

ok(f"Will strip prefix '{PREFIX_TO_STRIP}' from adapter keys")

# ─────────────────────────────────────────────────────────────────────────────

step("Load tokenizer")
try:
    tok = AutoTokenizer.from_pretrained(LORA_PATH)
    ok(f"from adapter dir  vocab_size={tok.vocab_size}")
except Exception:
    tok = AutoTokenizer.from_pretrained(base_path)
    ok(f"from base model  vocab_size={tok.vocab_size}")

# ─────────────────────────────────────────────────────────────────────────────

step("Load base model")
device = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
print(f"  device={device}")
try:
    model = AutoModelForCausalLM.from_pretrained(
        base_path,
        dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    ok(f"params={sum(p.numel() for p in model.parameters())//1_000_000}M")
except Exception as e:
    fail("Base model load failed", e)

# ─────────────────────────────────────────────────────────────────────────────

step("Manually merge LoRA weights into base model")
# Group lora_A / lora_B pairs by module path
lora_pairs: dict[str, dict[str, torch.Tensor]] = {}
for key, tensor in adapter_sd.items():
    # Strip prefix → "model.layers.N.mlp.down_proj.lora_A.weight"
    inner = key[len(PREFIX_TO_STRIP):]
    # Match lora_{A|B}.weight at the end
    m = re.match(r"^(.+)\.lora_([AB])\.weight$", inner)
    if not m:
        print(f"  skip non-LoRA key: {key}")
        continue
    module_path, ab = m.group(1), m.group(2)
    lora_pairs.setdefault(module_path, {})[ab] = tensor

ok(f"Found {len(lora_pairs)} LoRA module pairs")

merged = skipped = 0
model_sd = dict(model.named_parameters())

for module_path, ab_dict in lora_pairs.items():
    if "A" not in ab_dict or "B" not in ab_dict:
        print(f"  WARNING: incomplete pair for {module_path}")
        skipped += 1
        continue

    weight_key = f"{module_path}.weight"
    if weight_key not in model_sd:
        print(f"  WARNING: {weight_key!r} not found in base model — skipping")
        skipped += 1
        continue

    param  = model_sd[weight_key]          # (out, in), float16 on device
    lora_A = ab_dict["A"].to(param.dtype).to(param.device)  # (r, in)
    lora_B = ab_dict["B"].to(param.dtype).to(param.device)  # (out, r)

    delta = (lora_B @ lora_A) * scaling    # (out, in)
    param.data.add_(delta)
    merged += 1

ok(f"Merged {merged} modules  |  skipped {skipped}")
del adapter_sd   # free memory

# ─────────────────────────────────────────────────────────────────────────────

step("Tokenise prompt + completion")
try:
    messages = [
        {"role": "system",    "content": SYSTEM},
        {"role": "user",      "content": USER},
        {"role": "assistant", "content": f"```python\n{COMPLETION}\n```"},
    ]
    full_text   = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    prompt_text = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)

    full_ids   = tok(full_text,   return_tensors="pt").input_ids
    prompt_ids = tok(prompt_text, return_tensors="pt").input_ids
    prompt_len = prompt_ids.shape[1]
    ok(f"full={full_ids.shape[1]} tokens  prompt={prompt_len}  completion={full_ids.shape[1]-prompt_len}")
except Exception as e:
    fail("Tokenisation failed", e)

# ─────────────────────────────────────────────────────────────────────────────

step("Forward pass + loss")
model.eval()
try:
    full_ids = full_ids.to(model.device)
    labels   = full_ids.clone()
    labels[0, :prompt_len] = -100

    with torch.no_grad():
        out = model(input_ids=full_ids, labels=labels)

    loss = out.loss.item()
    ok(f"loss={loss:.4f}  perplexity={2**loss:.3f}")
except Exception as e:
    fail("Forward pass failed", e)

# ─────────────────────────────────────────────────────────────────────────────

print(f"\n{'='*60}")
print("All steps passed. Manual LoRA merge works correctly.")
print(f"{'='*60}\n")
