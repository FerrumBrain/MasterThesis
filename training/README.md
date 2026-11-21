# Training

Models in this thesis were fine-tuned with
[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory), run on a Kubernetes
cluster. **The framework itself is not vendored here** — only the configuration
and the modifications needed to reproduce the setup.

## Contents

| File | Purpose |
|---|---|
| `config.yaml` | LLaMA-Factory training config (Qwen2.5-Coder-7B-Instruct, LoRA). Paths are placeholders — set `output_dir` and `run_name` for your own storage. |
| `llama-factory-changes.patch` | Diff against the LLaMA-Factory fork this work used: S3-aware k8s job submission (`k8s/run.py`), cluster config, and the `data/dataset_info.json` entries registering every ShareGPT dataset produced by this repo. |

## Reproducing a training run

1. Clone LLaMA-Factory and apply the patch:

   ```bash
   git clone https://github.com/hiyouga/LLaMA-Factory.git
   cd LLaMA-Factory
   git apply /path/to/this/repo/training/llama-factory-changes.patch
   ```

   The patch adds `k8s/run.py`, modifies `k8s/config.yaml` and
   `k8s/example_llama_config.yaml`, and registers the datasets in
   `data/dataset_info.json`. It was generated against an internal fork, so
   hunks touching `k8s/` may need manual reconciliation against upstream.

2. Build the training data with this repo's pipeline (see the main README),
   then copy or symlink the ShareGPT JSON files into LLaMA-Factory's `data/`
   directory. The names must match the keys in `data/dataset_info.json`.

3. Edit `config.yaml` — set `output_dir`, `run_name`, and `dataset` /
   `eval_dataset` to the dataset keys you registered.

4. Launch:

   ```bash
   llamafactory-cli train config.yaml
   ```

## Notes on the configuration

- **LoRA vs full fine-tuning.** `config.yaml` uses LoRA. Full fine-tuning was
  also used during the project (DeepSpeed ZeRO-3, 2 GPUs); switch with
  `finetuning_type: full` and supply a DeepSpeed config.
- **`cutoff_len: 32768`** is deliberately large — AST and runtime-trace prompts
  are long. Shortening it silently truncates training targets.
- **Two-step datasets** (`*_two_step_*.json`) are 4-message conversations. To
  supervise only the final code turn, set `mask_history: true`; with the
  default `false`, both assistant turns contribute to the loss.
- **Merging adapters.** LoRA adapters were merged into the base model before
  serving — see `src/merge_lora_s3.py`. Serving adapters directly proved
  unstable in this setup.

## Not included

The evaluation scripts in `scripts/eval/` call `inference-deployment`, an
internal CLI that serves a model on the cluster and exposes it through an
OpenAI-compatible proxy. It is not public, so those scripts will not run
as-is outside that environment.

Nothing else depends on it. Serve the model yourself with any
OpenAI-compatible server — vLLM, SGLang, Ollama — and point the evaluation
scripts at it via `BASE_URL`; the evaluation logic is unchanged. See the
main README for details.
