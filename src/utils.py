import os
import random
import time
import logging

import openai
from dotenv import load_dotenv

load_dotenv()


class Prompt:
    system: str
    user: str

def query_llm(prompt: Prompt, max_retries=5, initial_backoff=1, temperature=1.0, max_tokens=10000, model_name="openai/gpt-5") -> str:
    load_dotenv()

    base_url = os.getenv("LITELLM_BASE_URL", "https://litellm.labs.jb.gg/")
    api_key = os.getenv("LITELLM_KEY", os.getenv("LITELLM_API_KEY", "not-needed"))

    client = openai.OpenAI(
        base_url=base_url,
        api_key=api_key
    )

    retries = 0
    backoff = initial_backoff

    while retries < max_retries:
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": prompt.system},
                    {"role": "user", "content": prompt.user}
                ],
                temperature=temperature,
                max_tokens=max_tokens
            )

            if response and response.choices:
                return response.choices[0].message.content
            else:
                logging.warning(f"Empty response from model. Retry {retries + 1}/{max_retries}")

        except Exception as e:
            logging.warning(f"Error during generation: {str(e)}. Retry {retries + 1}/{max_retries}")

        sleep_time = backoff + (random.random() * 2)
        logging.info(f"Waiting {sleep_time:.2f} seconds before retry...")
        time.sleep(sleep_time)
        backoff *= 2
        retries += 1

    return None