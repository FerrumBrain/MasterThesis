"""
Configuration options for execution tracing.
"""

from dataclasses import dataclass
from typing import Set, Dict, Any, Optional

@dataclass
class TracingConfig:
    """Configuration for execution tracing."""
    
    # Function tracing options
    trace_function_calls: bool = True
    trace_function_returns: bool = True
    trace_function_arguments: bool = True
    trace_function_timing: bool = True
    
    # Line tracing options
    trace_lines: bool = True  # Master switch for line tracing
    trace_all_lines: bool = False  # Trace every line regardless of changes
    trace_assignment_lines: bool = True  # Trace lines with assignments
    trace_operation_lines: bool = True  # Trace lines with operations
    trace_import_lines: bool = False  # Trace import statements
    trace_empty_lines: bool = False  # Trace empty/comment lines
    trace_docstring_lines: bool = False  # Trace docstring lines
    
    # Variable tracing options
    trace_variable_changes: bool = True
    trace_variable_types: bool = True
    trace_variable_values: bool = True
    trace_variable_history: bool = False  # Keep history of variable changes
    trace_variable_references: bool = False  # Track variable references
    
    # Code context options
    trace_code_context: bool = True
    trace_surrounding_lines: bool = True
    context_lines_count: int = 2
    
    # Control flow options
    trace_control_flow: bool = True
    trace_loops: bool = True
    trace_conditionals: bool = True
    
    # Exception handling
    trace_exceptions: bool = True
    
    # Execution path
    trace_execution_path: bool = True
    
    # Additional options
    ignored_functions: Set[str] = None  # Functions to ignore
    ignored_variables: Set[str] = None  # Variables to ignore
    max_value_length: int = 1000  # Max length for variable values
    max_trace_depth: int = None  # Max depth for call stack
    max_history_length: int = 10  # Max number of historical values to keep per variable
    
    def __post_init__(self):
        """Initialize default sets if None."""
        if self.ignored_functions is None:
            self.ignored_functions = set()
        if self.ignored_variables is None:
            self.ignored_variables = set()

# Global configuration instance
current_config = TracingConfig()

def configure(**kwargs) -> None:
    """
    Configure tracing options.
    
    Args:
        **kwargs: Configuration options to set
    
    Example:
        configure(
            trace_variable_changes=False,
            trace_function_timing=False,
            ignored_functions={'debug_print', 'logging_func'}
        )
    """
    global current_config
    for key, value in kwargs.items():
        if hasattr(current_config, key):
            setattr(current_config, key, value)
        else:
            raise ValueError(f"Unknown configuration option: {key}")

def get_config() -> TracingConfig:
    """Get the current configuration."""
    return current_config

def reset_config() -> None:
    """Reset configuration to defaults."""
    global current_config
    current_config = TracingConfig() 