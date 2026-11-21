"""
Download a HuggingFace model and save it locally.
"""

from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID   = "meta-llama/Meta-Llama-3.1-8B-Instruct"
OUTPUT_DIR = "models/meta-llama-3.1-8b-instruct"

if __name__ == "__main__":
    print(f"Downloading {MODEL_ID} → {OUTPUT_DIR}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Tokenizer saved.")

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
    model.save_pretrained(OUTPUT_DIR)
    print(f"Model saved to {OUTPUT_DIR}")
