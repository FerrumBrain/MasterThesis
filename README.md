# Program Context for LLM Code Generation

Master's thesis research on whether giving a language model an explicit
**representation of program structure or behaviour** — an abstract syntax tree,
a control-flow graph, or a runtime execution trace — helps it write and reason
about code better than source text alone.

Two benchmarks are used: **Codeforces** (write a program that passes hidden
tests) and **CRUXEval** (predict a function's input or output without running
it). Models are fine-tuned with LLaMA-Factory and evaluated against a sandboxed
Python executor.

📄 **[Thesis.pdf](Thesis.pdf)** is the final thesis (98 pages). The LaTeX
sources are in [`Thesis/`](Thesis/).

---

## The idea

A prompt normally contains the problem statement and nothing else. This work
adds a second channel of information — a *context modality* — and measures the
effect. Six families were implemented:

| Modality | What the model is shown | Where it comes from |
|---|---|---|
| `NONE` | problem statement only (baseline) | — |
| `NL` | a natural-language plan | prompt only |
| `AST` | full abstract syntax tree as JSON | `src/context_providers/ast_provider.py` |
| `CAST` | compressed AST — ~53 nodes vs ~287 | same provider, `compressed_ast_config.yaml` |
| `CFG` | control-flow graph, 5 levels of detail | `src/context_providers/cfg_provider.py` |
| `RUNTIME` | line-by-line execution trace with variable values | `src/context_providers/runtime_provider.py` |

Traces are often far too long for a prompt, so four compression strategies
exist (`src/context_providers/runtime_compressor.py`): step-boundary
truncation, loop folding, saturation, and a combined mode.

Each modality is also tested under three **prompting schemes**:

- **one-step** — produce the representation and the code in a single reply
- **two-step** — a 4-message conversation: *ask for the representation →
  representation → ask for code → code*, so training can mask the first turn
- **three-step** — an extra refinement turn (CFG variants only)

---

## Results

Full numbers for all **487 Codeforces** and **151 CRUXEval** runs are in
**[RUNS.md](RUNS.md)** (generated from the committed result files). Narrative
analysis is in **[codeforces_analysis.md](codeforces_analysis.md)** and the
thesis.

Baselines on the 422-problem Codeforces test set, solve rate (problems fully
solved):

| Model | Solve rate |
|---|---:|
| OlympicCoder-7B | 21.56 % |
| Qwen3-8B | 10.66 % |
| Qwen2.5-Coder-7B-Instruct | 7.35 % |
| LLaMA-3.1-8B-Instruct | ~3.5 % |

CRUXEval pass@1 for raw LLaMA-3.1-8B with the free prompt: **26.62 %** input
prediction, **42.75 %** output prediction.

The honest summary: **context modalities did not produce a general improvement
on Codeforces.** The informative results are in the failure modes — how often a
model's generated AST actually matches the AST of the code it then writes, and
how trace verbosity degrades output prediction. Those analyses are the
substance of the thesis, and the tooling here exists to measure them.

---

## Prerequisites

### 1. Python environment

Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.template .env        # then fill in values — see Configuration below
```

### 2. Piston sandbox — required for Codeforces evaluation

Generated solutions are executed in a sandbox, never on the host. Start the
container and register the Codeforces Python runtime:

```bash
docker run -d --platform=linux/amd64 --name piston_worker \
  -v piston-packages:/piston/packages \
  -e PORT=2000 -e PISTON_COMPILE_TIMEOUT=60000 -e PISTON_RUN_TIMEOUT=60000 \
  -e PISTON_OUTPUT_MAX_SIZE=1000000000 -e PISTON_MAX_FILE_SIZE=1000000000 \
  -e PISTON_DISABLE_NETWORKING=true \
  -e PISTON_REPO_URL=https://github.com/guipenedo/piston/releases/download/pkgs/index \
  -p 2000:2000 \
  ghcr.io/engineer-man/piston@sha256:63b5654156a89c5a2ad281aface21416615d62ec056d88efe8fcd307ce73575a

curl -X POST http://localhost:2000/api/v2/packages \
  -H "Content-Type: application/json" \
  -d '{"language": "codeforces", "version": "1.0.0"}'
```

### 3. CRUXEval — required for CRUXEval evaluation

`src/eval/run_crux_eval.py` shells out to the upstream repository for scoring,
so it must be cloned next to this one:

```bash
git clone https://github.com/facebookresearch/cruxeval.git
cd cruxeval && uv pip install -r requirements-base.txt
```

### 4. An inference endpoint

Everything talks to an **OpenAI-compatible HTTP API**. Any server works —
[vLLM](https://github.com/vllm-project/vllm), SGLang, Ollama, or a hosted API.
Point `THESIS_BASE_URL` at it.

### 5. `runtime_executor` — separate project

[`runtime_executor/`](runtime_executor/) is a standalone Poetry project with
its own dependencies. Install it separately only if you want to work on the
tracer itself:

```bash
cd runtime_executor && poetry install
```

---

## Configuration

Set these in `.env` or the environment; all have working local defaults
(resolved in [`src/env.py`](src/env.py)).

| Variable | Default | Purpose |
|---|---|---|
| `THESIS_BASE_URL` | `http://localhost:8000/v1` | OpenAI-compatible endpoint |
| `THESIS_API_KEY` | `not-needed` | key for that endpoint |
| `THESIS_DATA_ROOT` | `<repo>/data` | dataset location |
| `THESIS_NAMESPACE` | *(empty)* | namespace prefix for served models |
| `THESIS_MODEL_PREFIX` | *(empty)* | prefix applied to model names |
| `THESIS_S3_BUCKET` / `THESIS_S3_PREFIX` | *(empty)* | checkpoint storage |
| `PISTON_URL` | `http://localhost:2000/api/v2` | sandbox API |

---

## Repository map

```
src/
  env.py                   environment-driven paths and endpoints
  utils.py                 query_llm, evaluate_solution (parallel Piston), dataset IO
  context_providers/       AST, CAST, CFG, runtime trace + trace compression
  data_processing/         the dataset pipeline (see below)
  eval/                    Codeforces and CRUXEval runners + diagnostics
  prompt_opt/              GEPA prompt optimisation
  useful/                  23 analysis notebooks and one-off diagnostics

prompts/
  codeforces/codeforces/   active prompts: modality × scheme (35 files)
  codeforces/DO_NOT_USE/   superseded prompts, kept to document a regression
  cruxeval/                input- and output-prediction prompts per modality

configs/                   YAML knobs for the AST, CFG and runtime providers
scripts/
  eval/                    batch orchestration: deploy → evaluate → tear down
  analysis/                result analysis, fidelity, loss, RUNS.md generator
  plots/                   every figure in the thesis
runtime_executor/          standalone execution tracer (own pyproject, has tests)
training/                  LLaMA-Factory config + patch — see training/README.md

data/                      datasets: raw, context-enriched, and ShareGPT training files
codeforces_results/        per-run summary.json (487 runs)
cruxeval_results/          per-run scored_results.json + generations.json (151 runs)
outputs/                   GEPA-optimised prompts
analysis_outputs/          small analysis reports
Thesis/ · Thesis.pdf       the thesis itself
```

Raw per-problem model output (~4.9 GB) is **not** committed; regenerate it with
the evaluation runners. Everything needed to reproduce the reported numbers is.

---

## Running it

All commands run **from the repository root**.

### Build the datasets

Raw Codeforces data comes from the public `open-r1/codeforces` and
`open-r1/codeforces-submissions` datasets. The full pipeline — enrich with
every context modality, then emit ShareGPT training files — is one script:

```bash
uv run python -m src.data_processing.pipeline_run_all
uv run python -m src.data_processing.pipeline_analyze   # sanity-check the output
```

Stages can also be run individually: `expand_with_ast` → `expand_with_runtime`
→ `expand_with_cfg` → `compress_runtime_data` → `convert_to_sharegpt_v3`.
This takes hours and needs Piston running, since trace collection executes code.

### Train

See **[training/README.md](training/README.md)**. Training used a
LLaMA-Factory fork; the config and a patch carrying the modifications are
included, but the framework itself is not vendored.

### Evaluate

```bash
# Codeforces
uv run python src/eval/run_codeforces_eval.py \
    --model-name <model> --reasoning-type CAST --eval-on-test

# CRUXEval
uv run python src/eval/run_crux_eval.py \
    --model-name <model> --mode output \
    --prompt-path prompts/cruxeval/output_few_shot_cast.yaml
```

Both resume from existing results, so an interrupted run can be restarted.
Results land in `codeforces_results/<modality>_<mode>/<model>/` and
`cruxeval_results/<prompt>/<mode>/<model>/`.

### Analyse and plot

```bash
uv run python scripts/analysis/generate_runs_index.py   # regenerate RUNS.md
uv run python scripts/analysis/run_cast_analysis.py     # CAST quality taxonomy
uv run python scripts/analysis/run_loss_analysis.py     # per-token loss by modality
uv run python scripts/plots/_plot_results.py            # headline figures
uv run python scripts/plots/_plot_fidelity.py           # trace fidelity figures
```

### Tests and linting

```bash
cd runtime_executor && poetry run pytest    # tracer tests
uv run ruff check src scripts configs
```

---

## What will not run outside the original environment

The batch orchestration scripts in `scripts/eval/` call **`inference-deployment`**,
an internal CLI that serves a model on a cluster and exposes it through an
OpenAI-compatible proxy. It is not public, so those 15 scripts will not run
as-is.

This affects orchestration only — deploy, wait for readiness, tear down. The
evaluation logic underneath (`src/eval/`) is endpoint-agnostic: serve the model
yourself, set `THESIS_BASE_URL`, and everything else works unchanged.

Training likewise ran on a LLaMA-Factory fork that is referenced by patch
rather than vendored.

---

## Citation

```bibtex
@mastersthesis{kudashev2026context,
  author = {Timur Kudashev},
  title  = {Program Context for LLM Code Generation},
  year   = {2026},
}
```

## License

[MIT](LICENSE). The Codeforces data derives from the `open-r1/codeforces`
datasets and retains their terms.
