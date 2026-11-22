"""
Loss analysis: raw LLaMA-3.1-8B vs best fine-tuned LoRA per modality.

For each modality, computes per-token NLL separately on:
  - Representation tokens  (AST/CAST JSON, runtime trace, CFG JSON)
  - Code tokens            (the ```python ... ``` block)

Then reports mean losses for base vs fine-tuned, verifying the fine-tuned
model achieves lower loss on both parts.

Usage:
    uv run python run_loss_analysis.py
    uv run python run_loss_analysis.py --modalities CAST RUNTIME_TRUNC  # subset
    uv run python run_loss_analysis.py --samples 50 --device cuda
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Optional

import boto3
import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from peft import PeftModel
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.table import Table
from rich import box
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── Config ─────────────────────────────────────────────────────────────────────

BASE_MODEL_ID  = "meta-llama/Llama-3.1-8B-Instruct"
S3_BUCKET      = os.getenv("THESIS_S3_BUCKET", "")
S3_TRAIN_BASE  = "Timur.Kudashev/thesis/results/codeforces/train/"
SHAREGPT_DIR   = Path("data/codeforces/sharegpt")
ADAPTER_CACHE  = Path(".cache/adapters")

# ── Modality registry ──────────────────────────────────────────────────────────
# Each entry: name, format_type, dataset_file, s3_run_dir, checkpoint, codeforces_best

MODALITIES = [
    dict(
        name         = "NONE",
        description  = "No representation — code only",
        format_type  = "none",            # only code turn
        dataset_file = "self_repair_merged_successful_train+ast+cast+clean_sharegpt_v3_none_nothink_ascii.json",
        s3_run_dir   = "llama31-8b-lora_expanded_merged_synthetic_successful_train_ascii_none_nothink_lora_32_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98",
        checkpoint   = "checkpoint-456",
        cf_solved    = 22,
    ),
    dict(
        name         = "AST",
        description  = "Compressed Abstract Syntax Tree (single-step think)",
        format_type  = "single_step",     # repr + code in one assistant turn
        dataset_file = "self_repair_merged_successful_train+ast+cast+clean_sharegpt_v3_ast_think_ascii.json",
        s3_run_dir   = "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_ast_think_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98",
        checkpoint   = "checkpoint-1589",
        cf_solved    = 13,
    ),
    dict(
        name         = "CAST",
        description  = "Compressed AST (two-step)",
        format_type  = "two_step",        # turn 1 = repr, turn 2 = code
        dataset_file = "self_repair_merged_successful_train+ast+cast+clean_sharegpt_v3_cast_two_step_ascii.json",
        s3_run_dir   = "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cast_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98",
        checkpoint   = "checkpoint-1135",
        cf_solved    = 15,
    ),
    dict(
        name         = "RUNTIME",
        description  = "Full execution trace (single-step think)",
        format_type  = "single_step",
        dataset_file = "self_repair_merged_successful_train+ast+cast+runtime+compressed+clean_sharegpt_v3_runtime_think_ascii.json",
        s3_run_dir   = "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_think_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98",
        checkpoint   = "checkpoint-1519",
        cf_solved    = 18,
    ),
    dict(
        name         = "RUNTIME_TRUNC",
        description  = "Budget-truncated trace (single-step think)",
        format_type  = "single_step",
        dataset_file = "self_repair_merged_successful_train+ast+cast+runtime+compressed+clean_sharegpt_v3_runtime_truncated_think_ascii.json",
        s3_run_dir   = "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_truncated_think_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98",
        checkpoint   = "checkpoint-1519",
        cf_solved    = 19,
    ),
    dict(
        name         = "RUNTIME_SAT",
        description  = "Saturation-truncated trace (two-step)",
        format_type  = "two_step",
        dataset_file = "self_repair_merged_successful_train+ast+cast+runtime+compressed+clean_sharegpt_v3_runtime_saturated_two_step_ascii.json",
        s3_run_dir   = "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_saturated_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98",
        checkpoint   = "checkpoint-1085",
        cf_solved    = 21,
    ),
    dict(
        name         = "RUNTIME_VARS",
        description  = "Variable-only trace (two-step)",
        format_type  = "two_step",
        dataset_file = "self_repair_merged_successful_train+ast+cast+runtime+compressed+clean_sharegpt_v3_runtime_vars_two_step_ascii.json",
        s3_run_dir   = "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_vars_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh",
        checkpoint   = "checkpoint-218",
        cf_solved    = 16,
    ),
    dict(
        name         = "CFG_STRUCT_FULL",
        description  = "Structural→Full CFG (two-step)",
        format_type  = "two_step",
        dataset_file = "self_repair_merged_successful_train+ast+cast+clean_sharegpt_v3_cfg_struct_full_two_step_ascii.json",
        s3_run_dir   = "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_struct_full_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98",
        checkpoint   = "checkpoint-226",
        cf_solved    = 16,
    ),
    dict(
        name         = "RUNTIME_LOOPS",
        description  = "Loop-annotated trace (two-step)",
        format_type  = "two_step",
        dataset_file = "self_repair_merged_successful_train+ast+cast+runtime+compressed+clean_sharegpt_v3_runtime_loops_two_step_ascii.json",
        s3_run_dir   = "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_loops_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98",
        checkpoint   = "checkpoint-1085",
        cf_solved    = 18,
    ),
    dict(
        name         = "RUNTIME_COMB",
        description  = "Combined trace (two-step)",
        format_type  = "two_step",
        dataset_file = "self_repair_merged_successful_train+ast+cast+runtime+compressed+clean_sharegpt_v3_runtime_combined_two_step_ascii.json",
        s3_run_dir   = "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_combined_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98",
        checkpoint   = "checkpoint-218",
        cf_solved    = 18,
    ),
    dict(
        name         = "CFG",
        description  = "Plain CFG (single-step)",
        format_type  = "single_step",
        dataset_file = "self_repair_merged_successful_train+ast+cast+clean_sharegpt_v3_cfg_think_ascii.json",
        s3_run_dir   = "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_think_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98",
        checkpoint   = "checkpoint-1130",
        cf_solved    = 14,
    ),
    dict(
        name         = "CFG_LEVELS",
        description  = "Level-annotated CFG (two-step)",
        format_type  = "two_step",
        dataset_file = "self_repair_merged_successful_train+ast+cast+clean_sharegpt_v3_cfg_levels_two_step_ascii.json",
        s3_run_dir   = "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_levels_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98",
        checkpoint   = "checkpoint-226",
        cf_solved    = 14,
    ),
    dict(
        name         = "CFG_STRUCT",
        description  = "Structural CFG (single-step)",
        format_type  = "single_step",
        dataset_file = "self_repair_merged_successful_train+ast+cast+clean_sharegpt_v3_cfg_struct_think_ascii.json",
        s3_run_dir   = "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_struct_think_lora_32_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98",
        checkpoint   = "checkpoint-452",
        cf_solved    = 16,
    ),
    dict(
        name         = "CFG_LSF",
        description  = "Levels+Structural+Full CFG (single-step)",
        format_type  = "single_step",
        dataset_file = "self_repair_merged_successful_train+ast+cast+clean_sharegpt_v3_cfg_levels_struct_full_think_ascii.json",
        s3_run_dir   = "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_levels_struct_full_think_lora_32_32_lr_3e-5_bs_32_ep_10_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98",
        checkpoint   = "checkpoint-2260",
        cf_solved    = 12,
    ),
]

# Ordered by Codeforces performance for display
MODALITIES = sorted(MODALITIES, key=lambda m: -m["cf_solved"])

# ── S3 download ─────────────────────────────────────────────────────────────────

def download_adapter(s3_client, run_dir: str, checkpoint: str, local_dir: Path) -> Path:
    """Download LoRA adapter files from S3 if not already cached."""
    dest = local_dir / f"{run_dir}__{checkpoint}"
    if dest.exists() and (dest / "adapter_config.json").exists():
        return dest

    dest.mkdir(parents=True, exist_ok=True)
    prefix = S3_TRAIN_BASE + run_dir + "/" + checkpoint + "/"

    ADAPTER_FILES = [
        "adapter_config.json",
        "adapter_model.safetensors",
    ]
    for fname in ADAPTER_FILES:
        key = prefix + fname
        local_path = dest / fname
        s3_client.download_file(S3_BUCKET, key, str(local_path))

    return dest


# ── Tokenization utilities ─────────────────────────────────────────────────────

def find_all_occurrences(haystack: list[int], needle: list[int]) -> list[int]:
    """Return all start indices where needle appears in haystack."""
    n, h = len(needle), len(haystack)
    return [i for i in range(h - n + 1) if haystack[i : i + n] == needle]


def build_token_masks(
    tokenizer: AutoTokenizer,
    sample: dict,
    format_type: str,
    max_length: int = 8192,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Tokenize the sample and return three tensors of length ≤ max_length:
        input_ids : [L]  — token ids
        repr_mask : [L]  — True for representation assistant tokens
        code_mask : [L]  — True for code assistant tokens

    For format_type="none":   repr_mask is all-False, code_mask covers the sole assistant turn.
    For "single_step":        repr_mask covers tokens before ```python, code_mask after.
    For "two_step":           repr_mask covers first assistant turn, code_mask covers last.
    """
    system = sample.get("system", "")
    convs  = sample["conversations"]

    messages = [{"role": "system", "content": system}] if system else []
    for c in convs:
        messages.append({"role": "user" if c["from"] == "user" else "assistant", "content": c["value"]})

    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    enc       = tokenizer(full_text, return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"][0][:max_length]
    L         = len(input_ids)
    ids_list  = input_ids.tolist()

    repr_mask = torch.zeros(L, dtype=torch.bool)
    code_mask = torch.zeros(L, dtype=torch.bool)

    # ── Find assistant turn boundaries ────────────────────────────────────────
    # LLaMA 3.1 format: <|start_header_id|>assistant<|end_header_id|>\n\n{content}<|eot_id|>
    # We locate the assistant header token sequence and the EOT token.

    asst_header_text = "<|start_header_id|>assistant<|end_header_id|>\n\n"
    asst_header_ids  = tokenizer(asst_header_text, add_special_tokens=False)["input_ids"]
    eot_id           = tokenizer.convert_tokens_to_ids("<|eot_id|>")

    asst_starts = find_all_occurrences(ids_list, asst_header_ids)
    asst_spans  = []  # (content_start, content_end) — end is exclusive, before <|eot_id|>

    for start in asst_starts:
        content_start = start + len(asst_header_ids)
        # Find the next eot_id after content_start
        try:
            eot_pos = next(
                i for i in range(content_start, L) if ids_list[i] == eot_id
            )
            asst_spans.append((content_start, eot_pos))
        except StopIteration:
            # Truncated sequence — include to end
            asst_spans.append((content_start, L))

    if not asst_spans:
        return input_ids, repr_mask, code_mask

    # ── Assign masks by format ────────────────────────────────────────────────

    if format_type == "none":
        # Single assistant turn = code
        s, e = asst_spans[-1]
        code_mask[s:e] = True

    elif format_type == "single_step":
        # One assistant turn: find ```python\n to split repr vs code
        s, e = asst_spans[-1]
        # Tokenize the marker to find its token position
        py_marker      = "```python\n"
        py_marker_ids  = tokenizer(py_marker, add_special_tokens=False)["input_ids"]
        # Also try without newline (some samples may omit it)
        py_marker2_ids = tokenizer("```python", add_special_tokens=False)["input_ids"]

        marker_start: Optional[int] = None
        for marker_ids in (py_marker_ids, py_marker2_ids):
            hits = find_all_occurrences(ids_list[s:e], marker_ids)
            if hits:
                marker_start = s + hits[-1]  # use last occurrence (the code block)
                break

        if marker_start is not None:
            repr_mask[s:marker_start] = True
            code_mask[marker_start:e] = True
        else:
            # No marker found — treat the whole turn as code
            code_mask[s:e] = True

    elif format_type in ("two_step", "three_step"):
        # All turns except the last = representation, last = code
        for span in asst_spans[:-1]:
            repr_mask[span[0]:span[1]] = True
        s, e = asst_spans[-1]
        code_mask[s:e] = True

    return input_ids, repr_mask, code_mask


# ── Loss computation ───────────────────────────────────────────────────────────

@torch.no_grad()
def compute_per_token_loss(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Return per-token NLL of shape [L-1] (predicting token t+1 from prefix t)."""
    ids = input_ids.unsqueeze(0).to(device)
    out = model(ids)
    logits = out.logits[0]  # [L, V]

    # Shift: predict token[i+1] from logits[i]
    shift_logits = logits[:-1]           # [L-1, V]
    shift_labels = input_ids[1:].to(device)  # [L-1]

    per_tok = F.cross_entropy(shift_logits, shift_labels, reduction="none")
    return per_tok.cpu()  # [L-1]


def masked_mean(loss_vec: torch.Tensor, mask: torch.Tensor) -> Optional[float]:
    """Average loss over tokens where mask is True (shifted by 1 for next-token prediction)."""
    # loss_vec[i] corresponds to predicting input_ids[i+1] given input_ids[:i+1]
    # mask[i] corresponds to input_ids[i], so we want mask[1:] to align with loss_vec
    effective_mask = mask[1:]
    if effective_mask.sum() == 0:
        return None
    return (loss_vec * effective_mask.float()).sum().item() / effective_mask.sum().item()


# ── Main evaluation loop ───────────────────────────────────────────────────────

def evaluate_modality(
    modality: dict,
    base_model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    s3_client,
    device: torch.device,
    num_samples: int,
    console: Console,
    sort_by_length: bool = True,
) -> tuple[dict | None, AutoModelForCausalLM]:
    """Run loss analysis for one modality. Returns (result dict, base_model).

    The base_model is reloaded fresh after adapter cleanup so the next modality
    starts from a clean state (PEFT 0.14 has no unload() method).
    """

    # ── Load dataset ──────────────────────────────────────────────────────────
    dataset_path = SHAREGPT_DIR / modality["dataset_file"]
    if not dataset_path.exists():
        console.print(f"  [red]Dataset not found:[/] {dataset_path}")
        return None, base_model

    with dataset_path.open() as f:
        data = json.load(f)

    # Sort by approximate token length (character count) and take the shortest N.
    # This avoids multi-hour runtimes caused by 100k-token RUNTIME_SATURATED traces
    # and prevents NaN results where the code turn is cut off by max_length truncation.
    if sort_by_length:
        data.sort(key=lambda s: sum(len(c["value"]) for c in s.get("conversations", [])))
    samples = data[:num_samples]
    max_chars = max(sum(len(c["value"]) for c in s.get("conversations", [])) for s in samples)
    console.print(
        f"  Loaded [cyan]{len(samples)}[/] shortest samples from [dim]{modality['dataset_file'][:60]}[/]"
        f"  (longest in selection: ~{max_chars:,} chars)"
    )

    # ── Download adapter from S3 ──────────────────────────────────────────────
    console.print(f"  Downloading adapter [yellow]{modality['checkpoint']}[/] from S3 …")
    adapter_path = download_adapter(
        s3_client,
        modality["s3_run_dir"],
        modality["checkpoint"],
        ADAPTER_CACHE,
    )
    console.print(f"  Adapter cached at [dim]{adapter_path}[/]")

    # ── Load PEFT model ───────────────────────────────────────────────────────
    # Wrap base_model with LoRA adapter.  To get base model losses we use the
    # disable_adapter() context manager (PEFT 0.14 does not have unload()).
    console.print("  Loading LoRA adapter …")
    ft_model = PeftModel.from_pretrained(base_model, str(adapter_path))
    ft_model.eval()

    # ── Compute losses ────────────────────────────────────────────────────────
    base_repr_losses, base_code_losses = [], []
    ft_repr_losses,   ft_code_losses   = [], []
    skipped = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("  [progress.description]{task.description}"),
        BarColumn(bar_width=30),
        TaskProgressColumn(),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task(f"Computing losses", total=len(samples))

        for i, sample in enumerate(samples):
            try:
                ids, repr_mask, code_mask = build_token_masks(
                    tokenizer, sample, modality["format_type"]
                )
            except Exception:
                skipped += 1
                progress.advance(task)
                continue

            if ids.numel() < 4:
                skipped += 1
                progress.advance(task)
                continue

            try:
                # Base model losses: disable LoRA contribution in-place
                with ft_model.disable_adapter():
                    base_loss = compute_per_token_loss(ft_model, ids, device)

                # Fine-tuned losses: normal forward pass
                ft_loss = compute_per_token_loss(ft_model, ids, device)
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if "out of memory" not in str(e).lower():
                    raise
                console.print(f"  [red]OOM on sample {i} (len={len(ids)}), skipping[/]")
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                skipped += 1
                progress.advance(task)
                continue

            brl = masked_mean(base_loss, repr_mask)
            bcl = masked_mean(base_loss, code_mask)
            frl = masked_mean(ft_loss,   repr_mask)
            fcl = masked_mean(ft_loss,   code_mask)

            if brl is not None:
                base_repr_losses.append(brl)
                ft_repr_losses.append(frl)
            if bcl is not None:
                base_code_losses.append(bcl)
                ft_code_losses.append(fcl)

            progress.advance(task)

    # ── Cleanup: delete the PEFT wrapper and reload a fresh base model ────────
    # PEFT 0.14 injects LoRA modules into base_model in-place and has no
    # unload() method.  Reloading ensures the next modality starts clean.
    del ft_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    console.print("  Reloading clean base model for next modality …")
    del base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map=str(device),
        low_cpu_mem_usage=True,
    )
    base_model.eval()

    def safe_mean(lst):
        return sum(lst) / len(lst) if lst else None

    result = dict(
        name          = modality["name"],
        description   = modality["description"],
        format_type   = modality["format_type"],
        cf_solved     = modality["cf_solved"],
        n_repr        = len(base_repr_losses),
        n_code        = len(base_code_losses),
        skipped       = skipped,
        base_repr     = safe_mean(base_repr_losses),
        ft_repr       = safe_mean(ft_repr_losses),
        base_code     = safe_mean(base_code_losses),
        ft_code       = safe_mean(ft_code_losses),
    )
    return result, base_model


# ── Output helpers ─────────────────────────────────────────────────────────────

def fmt_loss(val: Optional[float]) -> str:
    return f"{val:.4f}" if val is not None else "  —   "


def delta_str(base: Optional[float], ft: Optional[float]) -> str:
    if base is None or ft is None:
        return "  —   "
    d = ft - base
    if d < 0:
        return f"[green]{d:+.4f}[/]"
    elif d > 0:
        return f"[red]{d:+.4f}[/]"
    return f"{d:+.4f}"


def print_modality_result(result: dict, console: Console) -> None:
    """Print a compact result block for one modality."""
    name = result["name"]
    ok_repr = (
        result["base_repr"] is not None
        and result["ft_repr"] is not None
        and result["ft_repr"] < result["base_repr"]
    )
    ok_code = (
        result["base_code"] is not None
        and result["ft_code"] is not None
        and result["ft_code"] < result["base_code"]
    )

    verdict = ""
    if result["format_type"] != "none":
        verdict_parts = []
        if ok_repr:
            verdict_parts.append("[green]repr ✓[/]")
        else:
            verdict_parts.append("[red]repr ✗[/]")
        if ok_code:
            verdict_parts.append("[green]code ✓[/]")
        else:
            verdict_parts.append("[red]code ✗[/]")
        verdict = "  " + "  ".join(verdict_parts)
    else:
        verdict = "  [green]code ✓[/]" if ok_code else "  [red]code ✗[/]"

    console.print(
        f"  {name:<20} "
        f"repr: base={fmt_loss(result['base_repr'])}  ft={fmt_loss(result['ft_repr'])}  Δ={delta_str(result['base_repr'], result['ft_repr'])}    "
        f"code: base={fmt_loss(result['base_code'])}  ft={fmt_loss(result['ft_code'])}  Δ={delta_str(result['base_code'], result['ft_code'])}"
        f"{verdict}"
    )


def print_summary_table(results: list[dict], console: Console) -> None:
    """Print the final summary table."""
    table = Table(
        title="Loss Analysis: Raw LLaMA vs Fine-tuned LoRA",
        box=box.ROUNDED,
        highlight=True,
        show_lines=True,
    )
    table.add_column("Modality",     style="bold cyan",   no_wrap=True)
    table.add_column("CF solved",    justify="right",     style="dim")
    table.add_column("Base repr",    justify="right")
    table.add_column("FT repr",      justify="right")
    table.add_column("Δ repr",       justify="right")
    table.add_column("Base code",    justify="right")
    table.add_column("FT code",      justify="right")
    table.add_column("Δ code",       justify="right")
    table.add_column("✓ repr",       justify="center")
    table.add_column("✓ code",       justify="center")

    for r in results:
        ok_repr = (
            r["base_repr"] is not None
            and r["ft_repr"] is not None
            and r["ft_repr"] < r["base_repr"]
        )
        ok_code = (
            r["base_code"] is not None
            and r["ft_code"] is not None
            and r["ft_code"] < r["base_code"]
        )

        def d(b, f):
            if b is None or f is None:
                return "—"
            v = f - b
            c = "green" if v < 0 else "red"
            return f"[{c}]{v:+.3f}[/{c}]"

        table.add_row(
            r["name"],
            f"{r['cf_solved']}/422",
            fmt_loss(r["base_repr"]) if r["base_repr"] else "—",
            fmt_loss(r["ft_repr"]) if r["ft_repr"] else "—",
            d(r["base_repr"], r["ft_repr"]),
            fmt_loss(r["base_code"]),
            fmt_loss(r["ft_code"]),
            d(r["base_code"], r["ft_code"]),
            "[green]✓[/]" if ok_repr else ("—" if r["base_repr"] is None else "[red]✗[/]"),
            "[green]✓[/]" if ok_code else "[red]✗[/]",
        )

    console.print()
    console.print(table)
    console.print()

    # Summary count
    repr_ok = sum(
        1 for r in results
        if r["base_repr"] is not None and r["ft_repr"] is not None and r["ft_repr"] < r["base_repr"]
    )
    code_ok = sum(
        1 for r in results if r["ft_code"] is not None and r["ft_code"] < r["base_code"]
    )
    repr_total = sum(1 for r in results if r["base_repr"] is not None)
    console.print(f"[bold]Repr lower (FT < base):[/] {repr_ok}/{repr_total}")
    console.print(f"[bold]Code lower (FT < base):[/] {code_ok}/{len(results)}")


# ── Entry point ────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Loss analysis: raw vs fine-tuned LLaMA")
    p.add_argument(
        "--modalities", nargs="*",
        choices=[m["name"] for m in MODALITIES] + ["ALL"],
        default=["ALL"],
        help="Which modalities to run (default: ALL)",
    )
    p.add_argument("--samples",           type=int, default=100,   help="Number of train samples per modality")
    p.add_argument("--device",            default="auto",           help="cuda / mps / cpu / auto")
    p.add_argument("--max-length",        type=int, default=4096,   help="Max sequence length (truncates longer); lower = faster (O(L^2) attention)")
    p.add_argument("--no-sort-by-length", action="store_true",      help="Disable sorting samples by length (default: take shortest N)")
    p.add_argument("--output",            default="loss_analysis_results.json", help="JSON output path")
    return p.parse_args()


def main():
    load_dotenv()
    args = parse_args()
    console = Console()

    # Device selection
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    # Filter modalities
    selected_names = args.modalities
    if "ALL" in selected_names:
        selected = MODALITIES
    else:
        selected = [m for m in MODALITIES if m["name"] in selected_names]

    console.print(Panel.fit(
        f"[bold cyan]Loss Analysis[/]: raw LLaMA-3.1-8B vs fine-tuned LoRA\n"
        f"Device: [yellow]{device}[/]  |  Samples per modality: [yellow]{args.samples}[/]  |  "
        f"Modalities: [yellow]{len(selected)}[/]",
        title="[bold]Setup",
    ))

    # S3 client
    s3_client = boto3.client("s3")

    # ── Load base model once ──────────────────────────────────────────────────
    console.rule("[bold]Loading base model")
    console.print(f"  [cyan]{BASE_MODEL_ID}[/]")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    tokenizer.padding_side = "right"

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map=str(device),
        low_cpu_mem_usage=True,
    )
    base_model.eval()
    console.print(f"  [green]Loaded[/]  dtype={next(base_model.parameters()).dtype}  "
                  f"device={next(base_model.parameters()).device}")

    out_path = Path(args.output)

    def save_results(results: list[dict]) -> None:
        json_results = [{k: (v if v is not None else None) for k, v in r.items()} for r in results]
        out_path.write_text(json.dumps(json_results, indent=2))

    # ── Resume: load already-processed results ────────────────────────────────
    import time
    all_results: list[dict] = []
    already_done: set[str] = set()
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text())
            all_results = existing
            already_done = {r["name"] for r in existing}
            console.print(
                f"[dim]Resuming from [cyan]{out_path}[/]: "
                f"skipping {len(already_done)} already-processed modalities: "
                f"{', '.join(sorted(already_done))}[/]"
            )
        except Exception as e:
            console.print(f"[yellow]Could not load existing results ({e}), starting fresh.[/]")

    # ── Process modalities ────────────────────────────────────────────────────
    run_start = time.monotonic()
    for i, mod in enumerate(selected, 1):
        console.rule(f"[bold]{mod['name']}[/] — {mod['description']}")
        if mod["name"] in already_done:
            console.print(f"  [dim]Skipping (already in {out_path})[/]")
            console.print()
            continue
        t0 = time.monotonic()
        result, base_model = evaluate_modality(
            mod, base_model, tokenizer, s3_client, device, args.samples, console,
            sort_by_length=not args.no_sort_by_length,
        )
        elapsed = time.monotonic() - t0
        total_elapsed = time.monotonic() - run_start
        mins, secs = divmod(int(elapsed), 60)
        tmins, tsecs = divmod(int(total_elapsed), 60)
        console.print(
            f"  [dim]⏱  modality {i}/{len(selected)}: "
            f"{mins}m {secs}s  |  total so far: {tmins}m {tsecs}s[/]"
        )
        if result is not None:
            all_results.append(result)
            print_modality_result(result, console)
            save_results(all_results)
            console.print(f"  [dim]Checkpoint saved → {out_path} ({len(all_results)} modalities done)[/]")
        console.print()

    # ── Print summary ─────────────────────────────────────────────────────────
    console.rule("[bold]Summary")
    print_summary_table(all_results, console)

    # ── Final save ────────────────────────────────────────────────────────────
    save_results(all_results)
    console.print(f"Results saved → [cyan]{out_path}[/]")


if __name__ == "__main__":
    main()
