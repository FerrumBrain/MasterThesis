import yaml

from configs.config import Config


class ASTConfig(Config):
    def __init__(self, base_config_path, ast_config_path):
        super().__init__(base_config_path)

        with open(ast_config_path, 'r', encoding='utf-8') as file:
            config = yaml.safe_load(file)
            self.ast_format = config.get('ast_format', 'json')
            self.include_statistics = config.get('include_statistics', False)
            self.num_examples = config.get('num_examples', 3)

            self.compress_docstrings = config.get('compress_docstrings', False)
            self.compress_special_nodes = config.get('compress_special_nodes', False)
            self.compress_function_args = config.get('compress_function_args', False)
            self.remove_ctx_fields = config.get('remove_ctx_fields', False)
            self.remove_module_node = config.get('remove_module_node', False)
            self.separate_method_bodies = config.get('separate_method_bodies', False)
