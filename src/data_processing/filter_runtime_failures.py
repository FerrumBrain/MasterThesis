"""
Filter processed HF datasets to remove low-quality samples:
  1. Missing problem description (description field is None/empty) — affects all datasets
  2. Failed runtime collection (null data, timeout, execution error) — runtime datasets only

Reads from:  data/codeforces/processed/*+ast+cast* datasets
Writes to:   data/codeforces/processed/*+clean datasets

  +ast+cast+clean                      — description filter only
  +ast+cast+runtime+clean              — description + runtime filter
  +ast+cast+runtime+compressed+clean   — same indices applied to compressed dataset

Usage (from repo root):
    uv run python -m src.data_processing.filter_runtime_failures
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from datasets import load_from_disk

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

BASE_NAMES = [
    "self_repair_merged_successful_train",
    "self_repair_successful_test",
]

PROCESSED_DIR = Path("data/codeforces/processed")


def _has_description(row: dict) -> bool:
    """Return True if the sample has a non-empty problem description."""
    return bool(row.get("description"))


def _runtime_ok(status_json: str | None, data: str | None) -> bool:
    """Return True only if the runtime trace was collected successfully."""
    if not data:
        # Explicitly skipped by the provider (global-scope vars, import *, etc.)
        return False
    try:
        s = json.loads(status_json or "{}")
    except Exception:
        return False
    return bool(s.get("success")) and not s.get("timeout")


def filter_ast_cast(ds_name: str) -> None:
    """Filter +ast+cast dataset: remove samples with missing description."""
    src_path = PROCESSED_DIR / ds_name
    dst_path = PROCESSED_DIR / f"{ds_name}+clean"

    if dst_path.exists():
        log.info(f"  {dst_path.name}  already exists — skipping")
        return

    log.info(f"Loading {src_path.name}")
    ds = load_from_disk(str(src_path))
    n = len(ds)

    keep_indices = [i for i, row in enumerate(ds) if _has_description(row)]
    no_desc = n - len(keep_indices)

    log.info(f"  {n} rows → {len(keep_indices)} kept  (removed {no_desc}: missing description)")

    ds.select(keep_indices).save_to_disk(str(dst_path))
    log.info(f"  Saved to {dst_path}")


def filter_runtime(ds_name: str) -> None:
    """Filter +runtime dataset: remove missing description AND failed runtime."""
    src_path = PROCESSED_DIR / ds_name
    dst_path = PROCESSED_DIR / f"{ds_name}+clean"

    if dst_path.exists():
        log.info(f"  {dst_path.name}  already exists — skipping")
        return

    log.info(f"Loading {src_path.name}")
    ds = load_from_disk(str(src_path))
    n = len(ds)

    no_desc = null_count = timeout_count = fail_count = 0
    keep_indices: list[int] = []

    for i, row in enumerate(ds):
        if not _has_description(row):
            no_desc += 1
            continue

        runtime_data = row.get("runtime_data")
        runtime_status = row.get("runtime_status")

        if not runtime_data:
            null_count += 1
            continue

        try:
            s = json.loads(runtime_status or "{}")
        except Exception:
            fail_count += 1
            continue

        if s.get("timeout"):
            timeout_count += 1
            continue
        if not s.get("success"):
            fail_count += 1
            continue

        keep_indices.append(i)

    removed = n - len(keep_indices)
    log.info(
        f"  {n} rows → {len(keep_indices)} kept  "
        f"(removed {removed}: no_desc={no_desc}, null={null_count}, "
        f"timeout={timeout_count}, fail={fail_count})"
    )

    ds.select(keep_indices).save_to_disk(str(dst_path))
    log.info(f"  Saved to {dst_path}")


def main() -> None:
    for base in BASE_NAMES:
        log.info("=" * 60)
        log.info(f"Processing: {base}")
        log.info("=" * 60)

        # 1. Filter +ast+cast (description only)
        filter_ast_cast(f"{base}+ast+cast")

        # 2. Filter +runtime (description + runtime)
        filter_runtime(f"{base}+ast+cast+runtime")

        # 3. Apply same combined filter to +compressed, keeping row alignment
        src_runtime = PROCESSED_DIR / f"{base}+ast+cast+runtime"
        src_compressed = PROCESSED_DIR / f"{base}+ast+cast+runtime+compressed"
        dst_compressed_clean = PROCESSED_DIR / f"{base}+ast+cast+runtime+compressed+clean"

        if dst_compressed_clean.exists():
            log.info(f"  {dst_compressed_clean.name}  already exists — skipping")
            continue

        if not src_compressed.exists():
            log.warning(f"  {src_compressed} not found — skipping compressed clean variant")
            continue

        log.info(f"Applying same filter to {src_compressed.name}")
        ds_runtime = load_from_disk(str(src_runtime))
        ds_compressed = load_from_disk(str(src_compressed))

        assert len(ds_runtime) == len(ds_compressed), (
            f"Row count mismatch: {src_runtime.name}={len(ds_runtime)}, "
            f"{src_compressed.name}={len(ds_compressed)}"
        )

        keep_indices = [
            i for i, row in enumerate(ds_runtime)
            if _has_description(row)
            and _runtime_ok(row.get("runtime_status"), row.get("runtime_data"))
        ]

        ds_compressed.select(keep_indices).save_to_disk(str(dst_compressed_clean))
        log.info(f"  Saved {len(keep_indices)} rows to {dst_compressed_clean}")

    log.info("Done.")


if __name__ == "__main__":
    main()
