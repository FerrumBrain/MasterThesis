# Debugging Plan: Proving Context-Induced Performance Degradation

**Date:** 2026-04-21
**Model:** LLaMA3.1-8B Instruct (`meta-llama/Meta-Llama-3.1-8B-Instruct`)
**Context:** Second reader review session. Goal: rigorously demonstrate that the fine-tuning
pipeline is mechanically correct and that the performance gap is attributable specifically to
the presence (or quality) of the context representation, not to a training-loop defect.

---

## 1. What We Already Know

| Evidence | What it proves |
|---|---|
| Near-100% pass@1 on CRUXEval with LoRA (rank=32, 15 epochs) | The training loop can overfit — gradient flow and loss computation are working |
| LR=0 → no change; LR=2e-10 → no change; large LR → loss and val-loss diverge | We are inside a "stability zone"; the chosen hyperparameters are not degenerate |
| Normal train-loss curves, grad-norm curves, val-loss curves | No gradient explosion, no NaN, no obvious data pipeline failure |
| RUNTIME_TRUNCATED (think, ep=7) achieves 47.38% out_free on CRUXEval vs 42.75% raw LLaMA baseline | At least one context modality provides a detectable benefit on CRUXEval |
| LLaMA raw baseline ~3.4%; NONE fine-tuned on synthetic = 5.21% | Synthetic data and training pipeline work — fine-tuning improves over baseline |
| Context-trained Codeforces models score 3–4% (below NONE fine-tuned 5.21% ceiling) | Adding context is the variable causing degradation vs the NONE fine-tuned model |

**To reproduce the stability-zone check runs, see Section 4.4 (run_lora2 configs).**

**What is NOT yet shown:** whether the degradation within context-trained models is caused by
(a) an implementation bug (wrong masking),
(b) train/test distribution mismatch introduced by context,
(c) the model overfitting to context patterns rather than learning to solve problems, or
(d) the context representation being actively harmful (distracting) at inference time.

---

## 2. Open Questions

1. **Masking correct?** Are context tokens (user message) properly masked to IGNORE_INDEX
   during training, so loss is computed only on code tokens?

2. **Loss decomposition:** For two-step models (CFG_STRUCT_FULL etc.), the first assistant
   turn (representation generation) and the second assistant turn (code) both contribute to
   loss by default. Is the representation-generation loss dominating and crowding out
   the code-generation signal?

3. **Overfitting vs generalization failure?** Does the fine-tuned model succeed on problems
   it was trained on (train pass@1) but fail on unseen problems (val/test pass@1)?
   High train / low val = overfitting. Low train AND low val = learning failure.

4. **Context harmful at inference?** If we take a context-trained model and evaluate it
   *without* context (using the NONE prompt), does performance improve?
   If yes → the model learned to rely on context tokens but is confused by them at test time.

5. **Is loss on code tokens specifically higher for context-trained models?**
   Even with correct masking, the presence of long context in the input could make it harder
   for the model to predict the correct code tokens (attention dilution, distribution shift).

---

## 3. Experiments

### E1 — Masking Verification *(no GPU, ~30 min)*

**What:** Inspect the exact token-level labels produced by LLaMA-Factory's supervised
processor for our ShareGPT training files. Confirm that user-message tokens (system prompt +
problem statement + context representation) are all set to IGNORE_INDEX (−100), and only
assistant-response tokens (the code) are trained.

**Why:** A masking bug would mean the model is partially trained to *reproduce the
context representation*, not just to generate code. This would explain poor code-generation
quality without appearing in any aggregate loss metric.

**Special case — two-step formats:** In two-step conversations (CFG_STRUCT_FULL, etc.),
LLaMA-Factory's `mask_history=False` default trains on ALL assistant turns.
The first assistant turn is the IR sketch; the second is the code.
Verify the turn boundary is parsed correctly and the IR turn is indeed contributing to loss.

**Script:** `src/eval/check_masking.py`

**Model:** `meta-llama/Meta-Llama-3.1-8B-Instruct` (use this as `--model-name`)

**Interpretation:**
- If context tokens appear in the label sequence (not IGNORE_INDEX) → masking bug → fix it.
- If masking is correct → eliminates hypothesis (a); proceed to E2–E4.

---

### E2 — Pass@1 on Training and Validation Subsets *(1–2 GPU hours)*

**What:** Evaluate a fine-tuned context model (and the NONE baseline) on:
- A random 200-problem subset of the **training** dataset
- The full **validation** set (281 problems)
- The fixed **test** set (422 problems, already done)

**Why:** This distinguishes two failure modes:
- *Overfitting:* train pass@1 >> val pass@1 ≈ test pass@1
  → model memorised training solutions, does not generalise
- *Learning failure:* train pass@1 ≈ val pass@1 ≈ test pass@1 (all low)
  → model never learned to solve problems even on the data it was trained on;
    context might be preventing learning

**Script:** `src/eval/run_codeforces_eval.py` extended with `--dataset-path` and
`--subset-size` flags (see modifications below).

**Suggested runs:**
```bash
# LLaMA NONE fine-tuned on training subset
uv run python src/eval/run_codeforces_eval.py \
  --model-name <llama_none_model> --model-dir <llama_none_model_dir> \
  --reasoning-type NONE --no-think \
  --dataset-path data/codeforces/codeforces_successful_train \
  --subset-size 200 --subset-seed 42

# LLaMA CAST fine-tuned on training subset (matching context format)
# Use the processed dataset that has cast_data field
uv run python src/eval/run_codeforces_eval.py \
  --model-name <llama_cast_model> --model-dir <llama_cast_model_dir> \
  --reasoning-type CAST --no-think \
  --dataset-path data/codeforces/processed/self_repair_merged_successful_train+ast+cast \
  --subset-size 200 --subset-seed 42

# Same models on validation set (already supported via --eval-on-val)
```

**Interpretation table:**

| train pass@1 | val pass@1 | Diagnosis |
|---|---|---|
| High (>40%) | Low (<15%) | Overfitting — model memorised train, doesn't generalise |
| Low (<15%) | Low (<15%) | Learning failure — context prevents code learning |
| High | ~Equal to train | No overfitting, but test performance is still low → test distribution shift |
| Low | Slightly higher than test | Context distribution mismatch at inference |

---

### E3 — Context Ablation at Inference *(2–4 GPU hours)*

**What:** Take an already-deployed context-trained model and evaluate it using two different
prompt formats:
1. **With context** (the training format, e.g. CAST prompt) — establishes baseline context-model score
2. **Without context** (NONE prompt, no representation injected) — tests if context hurts at inference

Also run the reverse: take the NONE-trained model and evaluate it with the CAST prompt
(injecting context it was not trained on).

**Why:** This directly tests whether context is harmful *at inference time* vs *during training*.

**Runs (all against the 422-problem test set):**
```bash
# LLaMA CAST fine-tuned, evaluated WITH context (expected: ~3.5%)
uv run python src/eval/run_codeforces_eval.py \
  --model-name <llama_cast_model> --reasoning-type CAST --no-think --eval-on-test

# LLaMA CAST fine-tuned, evaluated WITHOUT context (expected: Y%)
# If Y >> 3.5% → context at inference is the problem
uv run python src/eval/run_codeforces_eval.py \
  --model-name <llama_cast_model> --reasoning-type NONE --no-think --eval-on-test

# LLaMA NONE fine-tuned, evaluated WITH context (expected: Z%)
# If Z << 5.21% → unexpected context disrupts a model trained without it
uv run python src/eval/run_codeforces_eval.py \
  --model-name <llama_none_model> --reasoning-type CAST --no-think --eval-on-test
```

**Interpretation:**
- Y > X → context at inference hurts; the model's code quality is fine if context is stripped.
- Y ≈ X < NONE_baseline → context training damaged the model's code ability; stripping context
  at inference doesn't recover performance.
- Y ≈ NONE_baseline → context training had no net effect on code quality; the model simply
  ignores context tokens.
- Z << NONE_baseline → NONE model is sensitive to unexpected context → format sensitivity.

---

### E4 — Per-Token Loss Comparison *(2–3 GPU hours)*

**What:** For each model, compute the average negative log-probability of the reference
code tokens on a subset of validation problems (a proxy for cross-entropy loss on code).
Compare models trained with and without context.

For **two-step** context models: separately compute loss on representation-generation turns
and code-generation turns to see if representation learning is crowding out code learning.

**Why:** A model could have a low *aggregate* validation loss but high loss specifically on
the code tokens (if the representation tokens, which are longer, dominate the loss signal
and the model learns to reproduce context without learning to generate code).

**Script:** `src/eval/compute_per_token_loss.py`

**Method:** Uses vLLM's `/v1/completions` endpoint with `echo=True, logprobs=1, max_tokens=0`
to score a known completion (the reference code) under the deployed model.

**Expected output:** Table like:

| Model | Avg code-token NLL | Median code-token NLL | N samples |
|---|---|---|---|
| LLaMA3.1-8B raw | ? | ? | 100 |
| LLaMA NONE fine-tuned (lr=3e-5, r32, ep=2) | ? | ? | 100 |
| LLaMA CAST fine-tuned (scored with CAST context) | ? | ? | 100 |
| LLaMA CAST fine-tuned (scored without context) | ? | ? | 100 |
| LLaMA RUNTIME fine-tuned | ? | ? | 100 |
| LLaMA RUNTIME_SATURATED fine-tuned | ? | ? | 100 |

**Interpretation:**
- CAST NLL (with context) < NONE NLL → context is actually helping the model predict code;
  poor pass@1 may be due to other reasons (e.g. off-by-one errors not penalised in NLL)
- CAST NLL (with context) > NONE NLL → context is actively making code harder to predict;
  this would be strong evidence that context hurts
- Large gap between CAST-with-context and CAST-without-context → the model strongly
  uses/relies on the context token distribution

---

### E5 — Scrambled Context Test *(optional, 1–2 GPU hours)*

**What:** Evaluate a context-trained model where each problem receives the context from a
*different* problem (shuffled). If performance drops sharply compared to correct context,
the model is actually reading and using the context content (not just responding to its
presence). If performance is unchanged, the model has learned to ignore context entirely.

**Script:** Use existing eval script with a custom prompt-building function that loads context
from the dataset and shuffles problem→context assignments.

**When to run:** Only if E3 shows that correct context helps (i.e. with-context > without-context).

---

## 4. Implementation

### 4.1 `src/eval/check_masking.py`

Loads a ShareGPT JSON training file. Applies the LLaMA3.1 tokenizer's built-in chat template
(matching LLaMA-Factory's `llama3` template). Reconstructs which token positions would be
trained (IGNORE_INDEX=−100 for prompts, actual token IDs for responses). Prints a summary
and shows the trained text for visual verification.

```bash
# Single-step NONE (simplest case, sanity check)
uv run python -m src.eval.check_masking \
  --dataset-file data/codeforces/sharegpt_ascii/codeforces_successful_train_sharegpt_v3_none_nothink_ascii.json \
  --model-name meta-llama/Meta-Llama-3.1-8B-Instruct \
  --num-samples 5

# Single-step CAST (verify context tokens are masked)
# (file is on S3 / cluster; download first or point at local copy)
uv run python -m src.eval.check_masking \
  --dataset-file <path_to_gepa_cast_think_ascii.json> \
  --model-name meta-llama/Meta-Llama-3.1-8B-Instruct \
  --num-samples 5
```

For a two-step file (CFG_STRUCT_FULL — trains on IR turn AND code turn):
```bash
uv run python -m src.eval.check_masking \
  --dataset-file <path_to_gepa_cfg_struct_full_think_ascii.json> \
  --model-name meta-llama/Meta-Llama-3.1-8B-Instruct \
  --num-samples 3 --multi-turn
```

### 4.2 `src/eval/compute_per_token_loss.py`

Connects to a deployed vLLM model via the LiteLLM proxy. For each validation sample,
constructs the full chat prompt and scores the reference code completion using
vLLM's completions API with `echo=True, logprobs=1`.
Uses `meta-llama/Meta-Llama-3.1-8B-Instruct` tokenizer for prompt/completion boundary detection.

```bash
# Score NONE fine-tuned model on NONE validation samples
uv run python -m src.eval.compute_per_token_loss \
  --model-name llama31-sft-none \
  --sharegpt-file <path_to_gepa_none_nothink_ascii_val.json> \
  --tokenizer-name meta-llama/Meta-Llama-3.1-8B-Instruct \
  --num-samples 100 \
  --output reports/per_token_loss_none.json

# Score CAST fine-tuned model on CAST validation samples (with context)
uv run python -m src.eval.compute_per_token_loss \
  --model-name llama31-sft-cast \
  --sharegpt-file <path_to_gepa_cast_think_ascii_val.json> \
  --tokenizer-name meta-llama/Meta-Llama-3.1-8B-Instruct \
  --num-samples 100 \
  --output reports/per_token_loss_cast_with_context.json

# Score CAST fine-tuned model on NONE validation samples (without context)
uv run python -m src.eval.compute_per_token_loss \
  --model-name llama31-sft-cast \
  --sharegpt-file <path_to_gepa_none_nothink_ascii_val.json> \
  --tokenizer-name meta-llama/Meta-Llama-3.1-8B-Instruct \
  --num-samples 100 \
  --output reports/per_token_loss_cast_without_context.json
```

### 4.3 `src/eval/run_codeforces_eval.py` (extended)

Added two new CLI flags:
- `--dataset-path PATH`: load evaluation problems from a local Arrow dataset (overrides
  both test and val defaults)
- `--subset-size N`: randomly sample N problems from the dataset (uses `--seed` for
  reproducibility)

This enables train-subset evaluation without a separate script.

---

### 4.4 `run_lora2.py` — Stability-Check and Reproduction Configs

A dedicated block of configs is pre-written in `run_lora2.py` under the comment
`# ── SECOND READER: Stability Verification`. Uncomment the desired config to run it.

**Available configs (all use NONE modality, LLaMA3.1-8B, dataset `self_repair_merged_train_ascii_gepa_none_nothink`):**

| Config name | LR | Purpose |
|---|---|---|
| `stability_lr0` | 0 | Zero-LR: train loss must stay constant; proves no-op when lr=0 |
| `stability_lr_tiny` | 2e-10 | Negligible LR: essentially no change; validates "stability zone" lower bound |
| `stability_lr_high` | 1e-3 | High LR: expect rapid loss spike and val-loss divergence |
| `stability_lr_nominal` | 3e-5, ep=2 | Nominal best: reproduces the known 5.21% result |

All configs run 2 epochs and log every ~113 steps to W&B, which is enough to see the curve shape.

---

## 5. Suggested Execution Order

```
Day 1 (no GPU):
  1. Run E1 (check_masking.py) on all context modality training files.
     Record: is masking correct? Any surprises in two-step files?

Day 2 (GPU cluster):
  2. Deploy context model + NONE model (or use already-deployed ones).
  3. Run E3: context ablation on test set.
     Two runs per model pair (~1h total).

Day 3 (GPU cluster):
  4. Run E2: train-subset evaluation.
     Two to four runs (~2h).

Day 4 (GPU cluster):
  5. Run E4: per-token loss analysis.
     ~1h for 100 samples per model.
     Compile results table.

Day 5 (analysis):
  6. Synthesise all results into a single narrative.
  7. If E3 shows context helps at inference (E3-result: with-context > without-context),
     also run E5 (scrambled context).
```

---

## 6. What a Convincing Proof Looks Like

To satisfy the second reader's concern, you need to show **at least** the following:

1. **Masking is correct** (E1 shows no context tokens in the label sequence).
2. **The training loop learns something** (E2 shows high or moderate train pass@1,
   proving the model does fit the training distribution).
3. **The degradation is context-specific** (E3 shows a clear gap between
   with-context and without-context evaluation, OR E4 shows higher code-token NLL
   for context-trained models).

If all three hold, the argument is: the pipeline is correct, the model fits the
training data, but context representations either (a) harm code learning or (b) do not
transfer to test-time usage, and this is the source of the observed degradation.
