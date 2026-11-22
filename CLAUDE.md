# CLAUDE.md

Guidance for Claude Code (claude.ai/code) when working in this repository.
See [README.md](README.md) for the full project description; this file covers
the conventions that are easy to get wrong.

## Project overview

Master's thesis research on whether augmenting prompts with **program context**
— AST, compressed AST (CAST), control-flow graphs, and runtime execution traces
— improves LLM code generation on Codeforces and CRUXEval. Models are
fine-tuned with LLaMA-Factory (LoRA and full fine-tuning), served through an
OpenAI-compatible endpoint, and evaluated against a Piston sandbox.

## Setup

```bash
uv sync
cp .env.template .env
```

**All commands run from the repository root** — imports use the `src.` prefix.

## Conventions that matter

- **Configuration is environment-driven.** Paths, endpoints, namespaces, model
  prefixes and bucket locations resolve through `src/env.py`, which reads
  `THESIS_*` variables and falls back to working local defaults. Do not
  reintroduce absolute paths, cluster hostnames or bucket names into source.
- **No credentials or internal infrastructure identifiers in tracked files.**
  This includes notebook outputs.
- **Scripts are organised by role**: `scripts/eval/` orchestration,
  `scripts/analysis/` analysis, `scripts/plots/` figures. Scripts in these
  subdirectories resolve the repo root with `Path(__file__).resolve().parents[2]`.
- **Root-level PNGs and `*_results.json` stay at the root** — analysis scripts
  read and write them at root-relative paths. Moving them breaks the pipeline.
- **Lint rules are deliberately narrow** (`E9,F63,F7,F82` in `pyproject.toml`):
  genuine errors, not style. The full ruff default reports ~800 style issues in
  research code; do not "fix" them wholesale.

## Architecture

```
raw HF datasets  →  expand_with_ast / expand_with_runtime / expand_with_cfg
                 →  compress_runtime_data
                 →  convert_to_sharegpt_v3  (ShareGPT JSON)
                 →  LLaMA-Factory training  (training/config.yaml)
                 →  OpenAI-compatible endpoint
                 →  run_codeforces_eval  →  Piston sandbox
```

The whole pipeline runs via `src/data_processing/pipeline_run_all.py`;
`pipeline_analyze.py` sanity-checks the output.

### Key files

- `src/env.py` — environment-driven paths, endpoints, `served_model_name()`
- `src/utils.py` — `query_llm()`, `evaluate_solution()` (parallel Piston),
  `load_dataset()` / `save_dataset()` (Arrow, JSON, Parquet, HF, S3),
  `load_prompt()`, `format_problem_statement()`,
  `extract_last_python_code_block()`, `replace_non_ascii()`
- `src/context_providers/ast_provider.py` — AST and CAST, driven by
  `configs/ast_config/{ast_config,compressed_ast_config}.yaml`
- `src/context_providers/cfg_provider.py` — CFG at five levels of detail
- `src/context_providers/runtime_provider.py` — line-level execution traces
- `src/context_providers/runtime_compressor.py` — truncate / loops / saturate /
  combined trace compression
- `src/eval/run_codeforces_eval.py` — query → extract code → Piston → score.
  Has argparse; resumes from existing results.
- `src/eval/run_crux_eval.py` — delegates scoring to the cloned cruxeval repo
- `scripts/analysis/generate_runs_index.py` — regenerates `RUNS.md`

### Prompts

`prompts/codeforces/codeforces/` is active; `prompts/codeforces/DO_NOT_USE/`
holds superseded versions kept to document a regression. Each YAML has
`system_prompt`, `problem_statement` (templated with `{title}`,
`{description}`, `{input_format}`, `{output_format}`, `{examples}`, `{note}`,
`{time_limit}`, `{memory_limit}`), `user_prompt`, and optionally
`assistant_answer_template`.

Naming: `prompt_<MODALITY>_<scheme>.yaml`, where scheme is `reasoning`
(one-step), `two_step`, or `three_step`.

### Data

- **Raw / processed**: HuggingFace Arrow under `data/codeforces/{raw,processed}/`.
  Processed adds `ast_data`, `compressed_ast_data`, `cfg_*_data`,
  `runtime_data`, `runtime_vars_data`, and the compressed trace variants.
- **ShareGPT**: `data/codeforces/sharegpt/`, named
  `<dataset>_sharegpt_v3_<modality>_<scheme>_ascii.json`.
- Datasets are committed. Raw per-problem evaluation output is not (~4.9 GB).

### Results

`codeforces_results/<modality>_<mode>/<model>/summary.json` and
`cruxeval_results/<prompt>/<mode>/<model>/scored_results.json` are committed.
Codeforces rates are **fractions** (0.2156); cruxeval `pass_at_1` is **already a
percentage** (29.5). `RUNS.md` indexes every run.

## Testing and linting

```bash
uv run ruff check .
PYTHONPATH="$PWD:$PWD/runtime_executor" uv run --with pytest --no-project \
  python -m pytest runtime_executor/execution_tracer/tests
```

One tracer test is `xfail(strict)`: exception tracing emits nothing despite
`trace_exceptions=True`. If that bug is fixed, the test will start failing and
the marker should be removed.

## Not in this repository

Training used a LLaMA-Factory fork — `training/` carries the config and a patch,
not the framework. The batch scripts in `scripts/eval/` call
`inference-deployment`, an internal CLI that serves models on a cluster; it is
not public, so those scripts will not run as-is. Evaluation logic itself is
endpoint-agnostic via `THESIS_BASE_URL`.
