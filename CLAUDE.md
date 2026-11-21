# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Master's thesis research on improving LLM code generation for competitive programming (Codeforces, CRUXEval) by augmenting prompts with program context — AST representations and runtime traces. Models (Qwen2.5-Coder-7B) are fine-tuned via full fine-tuning (FFT) or LoRA using LLaMA-Factory, deployed on a JetBrains Research Kubernetes cluster, and evaluated against a Piston code execution sandbox.

## Setup

```bash
uv sync                          # install dependencies
cp .env.template .env            # then set LITELLM_KEY
```

All scripts must be run from the repo root (imports use `src.` prefix).

For CRUXEval benchmark:
```bash
git clone git@github.com:facebookresearch/cruxeval.git
cd cruxeval && uv pip install -r requirements-base.txt
```

## Running Evaluations

### Codeforces
Requires a local Piston Docker container for sandboxed Python execution:
```bash
docker run -d --platform=linux/amd64 --name piston_worker \
  -v piston-packages:/piston/packages \
  -e PORT=2000 -e PISTON_COMPILE_TIMEOUT=60000 -e PISTON_RUN_TIMEOUT=60000 \
  -e PISTON_OUTPUT_MAX_SIZE=1000000000 -e PISTON_MAX_FILE_SIZE=1000000000 \
  -e PISTON_DISABLE_NETWORKING=true \
  -e PISTON_REPO_URL=https://github.com/guipenedo/piston/releases/download/pkgs/index \
  -p 2000:2000 \
  ghcr.io/engineer-man/piston@sha256:63b5654156a89c5a2ad281aface21416615d62ec056d88efe8fcd307ce73575a

curl -X POST http://localhost:2000/api/v2/packages -H "Content-Type: application/json" \
  -d '{"language": "codeforces", "version": "1.0.0"}'
```

Configure `MODEL_NAME`, `MODEL_DIR`, `REASONING_TYPE`, and `EVAL_ON_TEST` at the top of `src/eval/run_codeforces_eval.py`, then run it. Results are written incrementally to `codeforces_results/<reasoning>_<think_suffix>/<model_dir>/results.json` and `summary.json`. The script resumes from existing results if restarted.

### CRUXEval
1. Deploy model: `inference-deployment create -- --config-path configs/code_modeling --config-name example-10min namespace=code-modeling model.served_model_name=tkudas-<MODEL_NAME> model.model_path="<PATH>" autoscaler.idle_seconds=6000`
2. Wait for `watch -n 10 inference-deployment list -n code-modeling --check-litellm` to show `litellm: ok`
3. Set `MODEL_NAME` and `MODEL_DIR` in `src/eval/run_crux_eval.py`, then run it

### Local model comparison (debug)
`src/eval/compare_local_models.py` loads two models locally (base + fine-tuned) and compares token-level outputs on a single Codeforces problem. Useful for debugging fine-tuning regressions.

## Linting

Pre-commit hooks are configured in `infra/` (ruff + mypy + YAML validation):
```bash
cd infra
uv run pre-commit install
uv run pre-commit run --all-files
```

## Architecture

### Full Pipeline
```
raw Arrow datasets  →  expand_with_ast.py / expand_with_runtime.py
                    →  convert_to_sharegpt_v3.py  (produces ShareGPT JSONL)
                    →  LLaMA-Factory training  (config.yaml)
                    →  vLLM + LiteLLM on cluster
                    →  run_codeforces_eval.py  →  Piston sandbox
```

### Key Source Files
- **`src/utils.py`** — all shared utilities: `query_llm()`, `evaluate_solution()` (parallel Piston execution), `load_dataset()` / `save_dataset()` (supports Arrow, JSON, Parquet, HuggingFace, S3), `load_prompt()`, `format_problem_statement()`, `extract_last_python_code_block()`, `replace_non_ascii()`, `remove_comments()`
- **`src/context_providers/ast_provider.py`** — `ASTContextProvider`: produces standard or compressed AST (CAST) JSON strings from Python source, driven by `configs/ast_config/ast_config.yaml` or `compressed_ast_config.yaml`
- **`src/context_providers/runtime_provider.py`** — `RuntimeContextProvider`: instruments Python code and collects line-level variable traces using first test-case stdin as input; config in `configs/runtime_config/`
- **`src/data_processing/convert_to_sharegpt_v3.py`** — main dataset conversion script; set `NAMES`, `REASONING_TYPE`, and `ADD_NO_THINK` at the top before running
- **`src/data_processing/expand_with_ast.py`** — enriches raw Arrow datasets with `ast_data` and `compressed_ast_data` fields; must run before AST/CAST ShareGPT conversion
- **`src/data_processing/expand_with_runtime.py`** — enriches datasets with `runtime_data` and `runtime_vars_data` fields; requires the `+ast+cast` processed dataset as input
- **`src/eval/run_codeforces_eval.py`** — end-to-end evaluation: query LLM → extract code block → run against Piston → save per-problem and aggregate results
- **`src/eval/run_crux_eval.py`** — CRUXEval evaluation; delegates scoring to the cloned cruxeval repo via subprocess
- **`src/merge_lora_s3.py`** — merges LoRA adapter weights into base model and uploads to S3

### Prompts
Located at `prompts/codeforces/codeforces/` (active) and `prompts/codeforces/DO_NOT_USE/` (deprecated). Each YAML has four fields: `system_prompt`, `problem_statement` (template with `{title}`, `{description}`, `{input_format}`, `{output_format}`, `{examples}`, `{note}`, `{time_limit}`, `{memory_limit}`), `user_prompt` (uses `{problem_statement}`), and optionally `assistant_answer_template`. One file per reasoning type: `NONE`, `AST`, `CAST`, `RUNTIME`, `RUNTIME_VARS`, `NL`.

### Data Format
- **Raw datasets**: HuggingFace Arrow format under `data/codeforces/raw/`; fields include `source` (solution code), `official_tests`, `generated_checker`, `input_mode`, `memory_limit`, `time_limit`, `examples`
- **Processed datasets**: same Arrow format but with additional `ast_data`, `compressed_ast_data`, `runtime_data`, `runtime_vars_data` fields; stored under `data/codeforces/processed/`
- **ShareGPT JSONL**: `{"system": "...", "conversations": [{"from": "user", "value": "..."}, {"from": "assistant", "value": "..."}]}`; stored under `data/codeforces/sharegpt_v2/` and S3 at `s3://jettrain-experiments/Timur.Kudashev/thesis/`

### Naming Convention for ShareGPT Files
```
<dataset_name>_sharegpt_v3_<reasoning_type_lower>_<no>think.json
```
Example: `self_repair_merged_successful_train+ast+cast_sharegpt_v3_cast_nothink.json`

### Environment Variables
- `LITELLM_KEY` — API key for the cluster-hosted LiteLLM proxy at `https://litellm.labs.jb.gg/`
- Piston: `localhost:2000/api/v2`, language runtime `cf_python3`
- S3 credentials loaded from environment for `load_dataset` / `save_dataset`

### Training
LLaMA-Factory config lives in `config.yaml` (repo root). The `LLaMa-Factory/` subdirectory is a copy/submodule of the framework. Model checkpoints land in `qwen-ft/` locally or on S3. Training is tracked in W&B at `jetbrains.wandb.io/machine-learning-methods-in-software-engineering/data-synthesis`.
