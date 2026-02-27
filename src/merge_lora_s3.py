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
S3_OUTPUT_PATH = "s3://jettrain-experiments/Timur.Kudashev/thesis/results/codeforces/sanity_check/train_on_test/qwen2-5-7b-coder-instruct_codeforces_test_lora_32_128_lr_2e-4_bs_8_do_0.05_ep_15/merged_model_6/"
LOCAL_TMP_DIR = "./tmp_merge"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # Changed this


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


def merge_and_save(base_model_name, adapter_path, output_path, device="cpu"):
    print(f"Loading base model: {base_model_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_name,
        trust_remote_code=True,
        use_fast=False
    )

    # Determine dtype based on device
    if torch.cuda.is_available():
        torch_dtype = torch.bfloat16
        device_map = "auto"  # Changed from device parameter
    else:
        torch_dtype = torch.float32
        device_map = None  # Changed: use None instead of "cpu"

    # Load base model
    print(f"Loading base model with dtype={torch_dtype}, device_map={device_map}")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch_dtype,
        device_map="cpu",
        trust_remote_code=True,
        low_cpu_mem_usage=False,  # Added: helps with memory efficiency
    )

    print(f"Loading adapter from: {adapter_path}")
    model = PeftModel.from_pretrained(
        model,
        adapter_path,
        torch_dtype=torch_dtype,  # Added: ensure adapter uses same dtype
        device_map="cpu"
    )

    # BEFORE saving
    print("Active adapters:", model.active_adapters)

    # Compare a weight before/after merge
    for name, param in model.named_parameters():
        if "q_proj" in name and "weight" in name:
            print("Sample weight mean:", param.float().mean().item())
            break

    print("Merging adapter into base model...")
    model = model.merge_and_unload()

    for name, param in model.named_parameters():
        if "q_proj" in name and "weight" in name:
            print("After merge weight mean:", param.float().mean().item())
            break

    print(f"Saving merged model locally to: {output_path}")
    model.save_pretrained(
        output_path,
        safe_serialization=True,  # Added: use safetensors format
        max_shard_size="5GB"  # Added: control shard size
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
        merge_and_save(BASE_MODEL, tmp_adapter_dir, tmp_merged_dir, device=DEVICE)
        remove_special_tokens(tmp_merged_dir)
        upload_to_s3(tmp_merged_dir, S3_OUTPUT_PATH)
    finally:
        if os.path.exists(LOCAL_TMP_DIR):
            print(f"Cleaning up local temporary directory: {LOCAL_TMP_DIR}")
            shutil.rmtree(LOCAL_TMP_DIR)


if __name__ == "__main__":
    main()