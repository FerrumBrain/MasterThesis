# Hyperparameter Sweep Design Report
*Generated 2026-04-22 — Codeforces evaluation sweep*

---

## 1. Objective

Define a clean, uniform hyperparameter grid across all 14 modalities, identify what
is already evaluated, what can be evaluated immediately from S3, and what (if anything)
still needs new training.

---

## 2. Canonical Configuration

All canonical runs share:
- **LoRA rank / alpha**: r=32, α=32
- **Learning rate**: 3e-5
- **Batch size**: 32 (per-GPU)
- **max_grad_norm**: 1
- **warmup_ratio**: 0.05 / **weight_decay**: 0.01
- **β₁/β₂**: 0.9 / 0.98
- **Framework**: LLaMA-Factory, 1 GPU

---

## 3. Recommended Thesis Grid (r32/a32 only)

### 3.1 Single-step modalities (all 14)

| Modality | ep=5 | ep=7 | ep=10 |
|---|---|---|---|
| NONE | ✓ | ✓ | ✓ |
| NL | ✓ | ✓ | ✓ |
| AST | ✓ | ✓ | ✓ |
| CAST | ✓ | ✓ | ✓ |
| RUNTIME | ✓ | ✓ | ✓ |
| RUNTIME_TRUNCATED | ✓ | ✓ | ✓ |
| RUNTIME_SATURATED | ✓ | ✓ | ✓ |
| RUNTIME_LOOPS | ✓ | ✓ | ✓ |
| RUNTIME_VARS | ✓ | ✓ | ✓ |
| RUNTIME_COMBINED | ✓ | ✓ | ✓ |
| CFG | ✓ | **S3→eval** | **S3→eval** |
| CFG_STRUCT | ✓ | **S3→eval** | **S3→eval** |
| CFG_LEVELS | ✓ | **S3→eval** | **S3→eval** |
| CFG_STRUCT_FULL | ✓ | **S3→eval** | **S3→eval** |
| CFG_LEVELS_STRUCT_FULL | ✓ | **S3→eval** | **S3→eval** |

Notes:
- All single-step modalities have ep=5/7/10 checkpoints in S3. The CFG family ep=7/10
  were trained but not yet evaluated (Group A in run_batch_eval.py, 10 runs).
- NONE/NL single-step ep=2 (r32) is evaluated; all other modalities have only r16/a32
  ep=2 data. **Decision: ep=2 is not part of the canonical r32 thesis grid** — it is
  retained as an exploratory note in the text.
- RUNTIME single-step only (no two-step format exists for basic RUNTIME).

### 3.2 Two-step modalities (12 modalities, no NONE/NL/RUNTIME)

Format: ep × mh(mask_history) grid, all r32/a32/lr=3e-5.

| Modality | ep=5 mh=F | ep=5 mh=T | ep=7 mh=F | ep=7 mh=T | ep=10 mh=F | ep=10 mh=T |
|---|---|---|---|---|---|---|
| AST | ✓ | ✓ | ✓ | **S3→eval** | ✓ | **S3→eval** |
| CAST | ✓ | ✓ | ✓ | ✓ | ✓ | **S3→eval** |
| RUNTIME_TRUNCATED | ✓ | ✓ | ✓ | **S3→eval** | ✓ | **S3→eval** |
| RUNTIME_SATURATED | ✓ | ✓ | ✓ | **S3→eval** | ✓ | **S3→eval** |
| RUNTIME_LOOPS | ✓ | ✓ | ✓ | **S3→eval** | ✓ | **S3→eval** |
| RUNTIME_VARS | ✓ | ✓ | ✓ | **S3→eval** | ✓ | **S3→eval** |
| RUNTIME_COMBINED | ✓ | ✓ | ✓ | **S3→eval** | ✓ | **S3→eval** |
| CFG | ✓ | ✓ | ✓ | **S3→eval** | ✓ | **S3→eval** |
| CFG_STRUCT | ✓ | ✓ | ✓ | **S3→eval** | ✓ | **S3→eval** |
| CFG_LEVELS | ✓ | ✓ | ✓ | **S3→eval** | ✓ | **S3→eval** |
| CFG_STRUCT_FULL | ✓ | ✓ | ✓ | **S3→eval** | ✓ | **S3→eval** |
| CFG_LEVELS_STRUCT_FULL | ✓ | ✓ | ✓ | **S3→eval** | ✓ | **S3→eval** |

Groups B and C in run_batch_eval.py cover 11 + 12 = 23 runs.

### 3.3 Three-step modalities (2 modalities: CFG_STRUCT_FULL, CFG_LEVELS_STRUCT_FULL)

Same ep×mh grid as two-step:

| Modality | ep=5 mh=F | ep=5 mh=T | ep=7 mh=F | ep=7 mh=T | ep=10 mh=F | ep=10 mh=T |
|---|---|---|---|---|---|---|
| CFG_STRUCT_FULL | ✓ | ✓ | ✓ | **S3→eval** | ✓ | **S3→eval** |
| CFG_LEVELS_STRUCT_FULL | ✓ | ✓ | ✓ | **S3→eval** | ✓ | **S3→eval** |

Group D in run_batch_eval.py covers 4 runs.

---

## 4. Gap Summary

| Group | Description | Runs | Status |
|---|---|---|---|
| A | CFG family single-step ep=7/10 | 10 | In S3, queued |
| B | All two-step ep=7 mh=T | 11 | In S3, queued |
| C | All two-step ep=10 mh=T | 12 | In S3, queued |
| D | Three-step ep=7/10 mh=T | 4 | In S3, queued |
| — | **Total** | **37** | No new training needed |

---

## 5. What to Include in the Thesis

### Recommended inclusion

**Single-step results table**: All 14 modalities × {5, 7, 10} epochs.
- Presents the fundamental question: does structured context help at all, and how
  does training duration interact with each context type?
- 42 data points, manageable as a heat-map or grouped bar chart.

**Two-step mh=F results table**: All 12 two-step modalities × {5, 7, 10} epochs.
- mh=F (train all turns) provides the most direct comparison with single-step.
- Answers: does a reasoning generation step improve the final code turn?
- 36 data points.

**Two-step mh=T ablation**: Paired comparison mh=F vs mh=T at the best epoch per
modality.
- Shows whether freezing the context-generation turn hurts or helps.
- Typically presented as a difference column rather than a full table.

**Three-step** (CFG_STRUCT_FULL, CFG_LEVELS_STRUCT_FULL only):
- Include as a compact subsection (2 modalities × 6 configs = 12 rows).
- Answers: does separating "understand CFG" from "write code" further help?

### Recommended exclusion

- **ep=2 r32 single-step**: Not trained for most modalities; only r16/a32 data exists.
  Present as a footnote explaining the exploratory r16 runs.
- **Exploratory lr=1e-5, lr=3e-6 runs**: Keep in codeforces_analysis.md for
  completeness; summarise in one sentence in the thesis ("lower lr underperformed
  lr=3e-5 at equivalent epochs").
- **lr=3e-6 runs**: Same — in analysis but not thesis tables.
- **r16/a32 exploratory runs**: Same treatment.

### Final thesis grid size

Format        | Modalities | Configs | Data points
--------------|------------|---------|------------
Single-step   | 14         | 3 ep    | 42
Two-step mh=F | 12         | 3 ep    | 36
Two-step mh=T | 12         | 3 ep    | 36 (or paired difference)
Three-step    | 2          | 6       | 12
**Total**     |            |         | **~126**

---

## 6. Checkpoint Number Reference

Dataset family               | Steps/epoch | ep=5 | ep=7 | ep=10
-----------------------------|-------------|------|------|------
AST / CAST two-step          | 227         | 1135 | 1589 | 2270
Runtime family (all)         | 217         | 1085 | 1519 | 2170
CFG family (all formats)     | 226         | 1130 | 1582 | 2260

_mh variants share the same checkpoint number as mh=F at the same epoch.

---

## 7. Action Items

1. **Run `uv run python run_batch_eval.py`** — this will evaluate all 37 queued models.
2. **Update `codeforces_analysis.md`** once results arrive (add Group A–D rows).
3. **Update `FineTuning.tex`** training grid table to reflect the full ep={5,7,10}
   sweep for CFG single-step (currently documented as ep={2,5} only).
4. No new training is required to complete the canonical sweep.
