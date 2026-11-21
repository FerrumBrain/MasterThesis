"""
Runtime trace compression strategies.

All functions take a post-processed trace string (output of
RuntimeContextProvider._postprocess_trace) and return a compressed string.

Available strategies
────────────────────
1. truncate_at_step_boundary(trace, max_tokens)
   Keep complete step-blocks until the token budget is reached, then add a
   truncation notice. Never cuts mid-block.

2. compress_loops(trace, show_first, show_last)
   Detect the dominant loop anchor (most-repeated `>>>` line) and show only
   the first `show_first` and last `show_last` iterations. The skipped count
   is noted in a single comment line.

3. truncate_at_line_saturation(trace, min_seen)
   Stop the trace once every unique source line has been executed at least
   `min_seen` times. Captures the full algorithm structure in one pass.

4. combine(trace, max_tokens, ...)
   Apply loop compression first, then fall back to step-boundary truncation
   if the result still exceeds the token budget. Recommended default.
"""

from __future__ import annotations

import re
import tiktoken
from typing import Optional

_ENC = tiktoken.get_encoding("cl100k_base")


# ─────────────────────────────────────────────────────────────────────────────
# Internal block utilities
# ─────────────────────────────────────────────────────────────────────────────

def _count_tokens(text: str) -> int:
    return len(_ENC.encode(text))


def _split_blocks(trace: str) -> list[list[str]]:
    """Split trace into paragraph-style blocks (separated by blank lines)."""
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in trace.splitlines():
        if line.strip():
            current.append(line)
        else:
            if current:
                blocks.append(current)
                current = []
    if current:
        blocks.append(current)
    return blocks


def _join_blocks(blocks: list[list[str]]) -> str:
    return "\n\n".join("\n".join(b) for b in blocks)


def _step_key(block: list[str]) -> Optional[str]:
    """
    Return the `>>> …` source line if this block is a Step block, else None.
    A Step block starts with '# Step:'.
    """
    if block and block[0].startswith("# Step:"):
        for line in block:
            if line.startswith(">>>"):
                return line
    return None


def _find_loop_anchor(blocks: list[list[str]]) -> Optional[str]:
    """
    Find the most-repeated step key — this is the loop header (e.g. the
    `for` or `while` line).  Returns None if no line repeats ≥3 times.
    """
    counts: dict[str, int] = {}
    for b in blocks:
        k = _step_key(b)
        if k is not None:
            counts[k] = counts.get(k, 0) + 1
    if not counts:
        return None
    anchor = max(counts, key=lambda k: counts[k])
    return anchor if counts[anchor] >= 3 else None


# ─────────────────────────────────────────────────────────────────────────────
# Strategy 1 — step-boundary truncation
# ─────────────────────────────────────────────────────────────────────────────

def truncate_at_step_boundary(trace: str, max_tokens: int) -> str:
    """
    Keep complete step/function blocks until the running token count exceeds
    `max_tokens`, then append a single truncation notice.

    Always keeps the last block (``# Program Output: …``) if it exists.
    """
    blocks = _split_blocks(trace)
    if not blocks:
        return trace

    # Separate the trailing output block so we always keep it
    output_block: Optional[list[str]] = None
    content_blocks = blocks
    if blocks[-1] and blocks[-1][0].startswith("# Program Output:"):
        output_block = blocks[-1]
        content_blocks = blocks[:-1]

    result: list[list[str]] = []
    tokens_used = 0

    for block in content_blocks:
        block_tokens = _count_tokens("\n".join(block))
        if tokens_used + block_tokens > max_tokens:
            remaining = len(content_blocks) - len(result)
            result.append([
                f"# [Trace truncated: budget {max_tokens} tokens reached; "
                f"{remaining} block(s) omitted]"
            ])
            break
        result.append(block)
        tokens_used += block_tokens

    if output_block is not None:
        result.append(output_block)

    return _join_blocks(result)


# ─────────────────────────────────────────────────────────────────────────────
# Strategy 2 — loop compression
# ─────────────────────────────────────────────────────────────────────────────

def compress_loops(
    trace: str,
    show_first: int = 2,
    show_last: int = 2,
) -> str:
    """
    Detect the dominant loop anchor and collapse the middle iterations.

    The trace is split into:
        [preamble blocks]
        [iteration 0]  ← anchor + all blocks until next anchor
        [iteration 1]
        …
        [iteration N]  ← last anchor + post-loop blocks (print, etc.)

    Output keeps the first `show_first` and last `show_last` iterations; the
    rest are replaced by a single comment noting the count.

    If no loop is detected (anchor repeats < 3 times) the trace is returned
    unchanged.
    """
    blocks = _split_blocks(trace)
    anchor = _find_loop_anchor(blocks)
    if anchor is None:
        return trace

    # ── Partition blocks into preamble + iterations ──────────────────────────
    preamble: list[list[str]] = []
    iterations: list[list[list[str]]] = []  # list of (list of blocks)
    current_iter: Optional[list[list[str]]] = None

    for block in blocks:
        key = _step_key(block)
        if key == anchor:
            if current_iter is not None:
                iterations.append(current_iter)
            current_iter = [block]
        elif current_iter is not None:
            current_iter.append(block)
        else:
            preamble.append(block)

    if current_iter:
        iterations.append(current_iter)

    n_iters = len(iterations)
    if n_iters <= show_first + show_last:
        return trace  # nothing to compress

    n_skip = n_iters - show_first - show_last

    result: list[list[str]] = list(preamble)
    for it in iterations[:show_first]:
        result.extend(it)
    result.append([
        f"# ... [{n_skip} loop iteration(s) skipped; "
        f"{n_iters} total iterations] ..."
    ])
    for it in iterations[-show_last:]:
        result.extend(it)

    return _join_blocks(result)


# ─────────────────────────────────────────────────────────────────────────────
# Strategy 3 — line-saturation truncation
# ─────────────────────────────────────────────────────────────────────────────

def truncate_at_line_saturation(trace: str, min_seen: int = 2) -> str:
    """
    Stop the trace after the loop anchor (most-repeated source line) has been
    executed `min_seen` times.

    Rationale: seeing the loop anchor once means we observed the first full
    loop iteration.  Seeing it twice gives one "warm" repetition so the model
    can observe how variables evolve across iterations.  Everything after that
    is repetition of the same pattern.

    If no loop is detected (anchor repeats < 3 times), the trace is returned
    unchanged.  Always retains the ``# Program Output:`` block.
    """
    blocks = _split_blocks(trace)
    if not blocks:
        return trace

    anchor = _find_loop_anchor(blocks)
    if anchor is None:
        return trace  # no loop — nothing to saturate

    output_block: Optional[list[str]] = None
    content_blocks = blocks
    if blocks[-1] and blocks[-1][0].startswith("# Program Output:"):
        output_block = blocks[-1]
        content_blocks = blocks[:-1]

    result: list[list[str]] = []
    anchor_count = 0

    for block in content_blocks:
        result.append(block)
        if _step_key(block) == anchor:
            anchor_count += 1
            if anchor_count >= min_seen:
                remaining = len(content_blocks) - len(result)
                if remaining > 0:
                    result.append([
                        f"# [Trace truncated: loop anchor seen {anchor_count}× "
                        f"(saturation at min_seen={min_seen}); "
                        f"{remaining} block(s) omitted]"
                    ])
                break

    if output_block is not None:
        result.append(output_block)

    return _join_blocks(result)


# ─────────────────────────────────────────────────────────────────────────────
# Strategy 4 — combined (recommended)
# ─────────────────────────────────────────────────────────────────────────────

def compress(
    trace: str,
    max_tokens: int = 8_000,
    loop_show_first: int = 2,
    loop_show_last: int = 2,
) -> str:
    """
    Recommended pipeline:
        1. Loop compression  (removes repetitive iterations)
        2. Step-boundary truncation  (caps any remaining overrun)

    Returns the compressed trace string.
    """
    if _count_tokens(trace) <= max_tokens:
        return trace  # already fits — skip compression

    out = compress_loops(trace, show_first=loop_show_first, show_last=loop_show_last)
    if _count_tokens(out) > max_tokens:
        out = truncate_at_step_boundary(out, max_tokens)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Convenience: count tokens in a trace
# ─────────────────────────────────────────────────────────────────────────────

def token_count(trace: str) -> int:
    return _count_tokens(trace)
