import yaml

from configs.config import Config


class RuntimeConfig:
    def __init__(self, runtime_config_path):
        with open(runtime_config_path, 'r', encoding='utf-8') as file:
            config = yaml.safe_load(file)

            # Function tracing options
            self.trace_function_calls = config.get('trace_function_calls', True)
            self.trace_function_returns = config.get('trace_function_returns', True)
            self.trace_function_arguments = config.get('trace_function_arguments', True)
            self.trace_function_timing = config.get('trace_function_timing', False)

            # Line tracing options
            self.trace_lines = config.get('trace_lines', True)
            self.trace_all_lines = config.get('trace_all_lines', False)
            self.trace_assignment_lines = config.get('trace_assignment_lines', True)
            self.trace_operation_lines = config.get('trace_operation_lines', True)
            self.trace_import_lines = config.get('trace_import_lines', False)
            self.trace_empty_lines = config.get('trace_empty_lines', False)
            self.trace_docstring_lines = config.get('trace_docstring_lines', False)

            # Variable tracing options
            self.trace_variable_changes = config.get('trace_variable_changes', False)
            self.trace_variable_types = config.get('trace_variable_types', True)
            self.trace_variable_values = config.get('trace_variable_values', True)
            self.trace_variable_history = config.get('trace_variable_history', False)
            self.trace_variable_references = config.get('trace_variable_references', False)

            # Code context options
            self.trace_code_context = config.get('trace_code_context', False)
            self.trace_surrounding_lines = config.get('trace_surrounding_lines', False)
            self.context_lines_count = config.get('context_lines_count', 2)

            # Control flow options
            self.trace_control_flow = config.get('trace_control_flow', False)
            self.trace_loops = config.get('trace_loops', False)
            self.trace_conditionals = config.get('trace_conditionals', False)
            self.trace_execution_path = config.get('trace_execution_path', False)

            # Exception handling
            self.trace_exceptions = config.get('trace_exceptions', True)

            # Additional options
            self.max_history_length = config.get('max_history_length', 5)

            # Execution settings
            self.timeout = config.get('timeout', 15)
