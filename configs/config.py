from dataclasses import dataclass
from typing import Optional, List
import os
import yaml

@dataclass
class Config:
    """Configuration settings"""
    # Paths
    path_to_train_dataset: str = ""
    path_to_val_dataset: str = ""

    # LLM settings
    model_name: str = "openai/gpt-5"
    temperature: float = 1.0
    max_tokens: int = 10000
    max_retries: int = 5
    initial_backoff: float = 1.0

    # API settings
    api_base_url: str = "https://litellm.labs.jb.gg/"
    api_key: str = "not-needed"

    def __init__(
        self, base_config_path
    ):
        #
        with open(base_config_path, 'r', encoding='utf-8') as file:
            config = yaml.safe_load(file)
            # Load paths settings
            paths_config = config.get('paths', {})
            self.path_to_train_dataset = paths_config.get('path_to_train_dataset', self.path_to_train_dataset)
            self.path_to_val_dataset = paths_config.get('path_to_val_dataset', self.path_to_val_dataset)

            # Load model settings
            model_config = config.get('model', {})
            self.model_name = model_config.get('model_name', self.model_name)
            self.temperature = model_config.get('temperature', self.temperature)
            self.max_tokens = model_config.get('max_tokens', self.max_tokens)
            self.max_retries = model_config.get('max_retries', self.max_retries)
            self.initial_backoff = model_config.get('initial_backoff', self.initial_backoff)
            
            # Load API settings
            api_config = config.get('api', {})
            self.api_base_url = api_config.get('api_base_url', self.api_base_url)
            self.api_key = api_config.get('api_key', self.api_key)
