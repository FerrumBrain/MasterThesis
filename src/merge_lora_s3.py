import json
import os
import shutil
import torch
import fsspec
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Constants
BASE_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
S3_ADAPTER_PATH = "s3://jettrain-experiments/Timur.Kudashev/thesis/results/codeforces/sanity_check/train_on_test/qwen2-5-7b-coder-instruct_codeforces_test_lora_32_128_lr_2e-4_bs_8_do_0.05_ep_15/checkpoint-2040/"
S3_OUTPUT_PATH = "s3://jettrain-experiments/Timur.Kudashev/thesis/results/codeforces/sanity_check/train_on_test/qwen2-5-7b-coder-instruct_codeforces_test_lora_32_128_lr_2e-4_bs_8_do_0.05_ep_15/merged_model_2/"
LOCAL_TMP_DIR = "./tmp_merge"


def download_from_s3(s3_path, local_path):
    print(f"Downloading from {s3_path} to {local_path}...")
    fs = fsspec.filesystem("s3")
    fs.get(s3_path, local_path, recursive=True)
    print("Download complete.")


def upload_to_s3(local_path, s3_path):
    print(f"Uploading from {local_path} to {s3_path}...")
    fs = fsspec.filesystem("s3")
    fs.put(local_path, s3_path, recursive=True)
    print("Upload complete.")


def merge_and_save(base_model_name, adapter_path, output_path):
    print(f"Loading base model: {base_model_name}")

    use_cuda = torch.cuda.is_available()
    torch_dtype = torch.bfloat16 if use_cuda else torch.float32

    print(f"Using device: {'cuda' if use_cuda else 'cpu'}")
    print(f"Using dtype: {torch_dtype}")

    tokenizer = AutoTokenizer.from_pretrained(
        base_model_name,
        trust_remote_code=True,
        use_fast=False
    )

    # Load base model
    print(f"Loading base model...")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch_dtype,
        device_map="auto" if use_cuda else None,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )

    print(f"Loading LoRA adapter from: {adapter_path}")
    model = PeftModel.from_pretrained(
        model,
        adapter_path,
        torch_dtype=torch_dtype,
    )

    # Check if adapter is trainable (shouldn't be for inference)
    print(f"Adapter is_trainable: {model.peft_config['default'].inference_mode == False}")

    print("Merging adapter into base model...")
    # CRITICAL: Don't move to CPU before merge, merge on the device the model is on
    model = model.merge_and_unload()

    print(f"Saving merged model to: {output_path}")
    model.save_pretrained(
        output_path,
        safe_serialization=True,
        max_shard_size="5GB"
    )
    tokenizer.save_pretrained(output_path)
    print("Model saved locally successfully.")


def remove_special_tokens(model_path):
    config_path = os.path.join(model_path, "tokenizer_config.json")
    if not os.path.exists(config_path):
        print(f"Warning: {config_path} not found, skipping token removal")
        return

    with open(config_path, 'r') as f:
        config = json.load(f)

    if 'extra_special_tokens' in config:
        del config['extra_special_tokens']
        print("Removed extra_special_tokens from tokenizer config")

        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)


def main():
    tmp_adapter_dir = os.path.join(LOCAL_TMP_DIR, "adapter")
    tmp_merged_dir = os.path.join(LOCAL_TMP_DIR, "merged")

    os.makedirs(tmp_adapter_dir, exist_ok=True)
    os.makedirs(tmp_merged_dir, exist_ok=True)

    try:
        download_from_s3(S3_ADAPTER_PATH, tmp_adapter_dir)
        merge_and_save(BASE_MODEL, tmp_adapter_dir, tmp_merged_dir)
        remove_special_tokens(tmp_merged_dir)
        upload_to_s3(tmp_merged_dir, S3_OUTPUT_PATH)
    finally:
        if os.path.exists(LOCAL_TMP_DIR):
            print(f"Cleaning up local temporary directory: {LOCAL_TMP_DIR}")
            shutil.rmtree(LOCAL_TMP_DIR)


if __name__ == "__main__":
    main()