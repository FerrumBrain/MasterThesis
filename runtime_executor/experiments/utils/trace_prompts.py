ALL_TRACING = """from execution_tracer import enable_tracing
from execution_tracer.config import configure
from typing import List

configure(
    # Function tracing options
    trace_function_calls=True,     # Enable/disable all function tracing
    trace_function_returns=True,   # Track return values
    trace_function_arguments=True, # Track function arguments
    trace_function_timing=True,    # Measure execution time

    # Line tracing options
    trace_lines=True,  # Master switch for line tracing
    trace_all_lines=False,  # Only trace specific types of lines
    trace_assignment_lines=True,  # Trace assignments
    trace_operation_lines=True,  # Trace operations
    trace_import_lines=False,  # Skip imports
    trace_empty_lines=False,  # Skip empty lines
    trace_docstring_lines=False,  # Skip docstrings

    # Variable tracing options
    trace_variable_changes=False,
    trace_variable_types=True,
    trace_variable_values=True,
    trace_variable_history=False,  # Keep history of values
    trace_variable_references=False,  # Track references

    # Code context options
    trace_code_context=True,
    trace_surrounding_lines=True,
    context_lines_count=2,

    # Control flow options
    trace_control_flow=False,
    trace_loops=False,
    trace_conditionals=False,
    # Execution path
    trace_execution_path=False,

    # Exception handling
    trace_exceptions=True,

    # Additional options
    ignored_functions=set(),
    max_history_length=5  # Keep last 5 values for history
)

enable_tracing("trace.txt")

"""

ALL_TRACING_NO_CONTEXT = """from execution_tracer import enable_tracing
from execution_tracer.config import configure
from typing import List

configure(
    # Function tracing options
    trace_function_calls=True,     # Enable/disable all function tracing
    trace_function_returns=True,   # Track return values
    trace_function_arguments=True, # Track function arguments
    trace_function_timing=True,    # Measure execution time

    # Line tracing options
    trace_lines=True,  # Master switch for line tracing
    trace_all_lines=False,  # Only trace specific types of lines
    trace_assignment_lines=True,  # Trace assignments
    trace_operation_lines=True,  # Trace operations
    trace_import_lines=False,  # Skip imports
    trace_empty_lines=False,  # Skip empty lines
    trace_docstring_lines=False,  # Skip docstrings

    # Variable tracing options
    trace_variable_changes=False,
    trace_variable_types=True,
    trace_variable_values=True,
    trace_variable_history=False,  # Keep history of values
    trace_variable_references=False,  # Track references

    # Code context options
    trace_code_context=False,
    trace_surrounding_lines=False,
    context_lines_count=2,

    # Control flow options
    trace_control_flow=False,
    trace_loops=False,
    trace_conditionals=False,
    # Execution path
    trace_execution_path=False,

    # Exception handling
    trace_exceptions=True,

    # Additional options
    ignored_functions=set(),
    max_history_length=5  # Keep last 5 values for history
)

enable_tracing("trace.txt")

"""

FUNCTION_CALLS_TRACING = """from execution_tracer import enable_tracing
from execution_tracer.config import configure
from typing import List

configure(
    # Function tracing options
    trace_function_calls=True,     # Enable/disable all function tracing
    trace_function_returns=True,   # Track return values
    trace_function_arguments=True, # Track function arguments
    trace_function_timing=True,    # Measure execution time

    # Line tracing options
    trace_lines=False,  # Master switch for line tracing
    trace_all_lines=False,  # Only trace specific types of lines
    trace_assignment_lines=False,  # Trace assignments
    trace_operation_lines=False,  # Trace operations
    trace_import_lines=False,  # Skip imports
    trace_empty_lines=False,  # Skip empty lines
    trace_docstring_lines=False,  # Skip docstrings

    # Variable tracing options
    trace_variable_changes=False,
    trace_variable_types=False,
    trace_variable_values=False,
    trace_variable_history=False,  # Keep history of values
    trace_variable_references=False,  # Track references

    # Code context options
    trace_code_context=False,
    trace_surrounding_lines=False,
    context_lines_count=2,

    # Control flow options
    trace_control_flow=False,
    trace_loops=False,
    trace_conditionals=False,
    # Execution path
    trace_execution_path=False,

    # Exception handling
    trace_exceptions=False,

    # Additional options
    ignored_functions=set(),
    max_history_length=5  # Keep last 5 values for history
)

enable_tracing("trace.txt")

"""

EXCEPTIONS_TRACING = """from execution_tracer import enable_tracing
from execution_tracer.config import configure
from typing import List

configure(
    # Function tracing options
    trace_function_calls=False,     # Enable/disable all function tracing
    trace_function_returns=False,   # Track return values
    trace_function_arguments=False, # Track function arguments
    trace_function_timing=False,    # Measure execution time

    # Line tracing options
    trace_lines=False,  # Master switch for line tracing
    trace_all_lines=False,  # Only trace specific types of lines
    trace_assignment_lines=False,  # Trace assignments
    trace_operation_lines=False,  # Trace operations
    trace_import_lines=False,  # Skip imports
    trace_empty_lines=False,  # Skip empty lines
    trace_docstring_lines=False,  # Skip docstrings

    # Variable tracing options
    trace_variable_changes=False,
    trace_variable_types=False,
    trace_variable_values=False,
    trace_variable_history=False,  # Keep history of values
    trace_variable_references=False,  # Track references

    # Code context options
    trace_code_context=False,
    trace_surrounding_lines=False,
    context_lines_count=2,

    # Control flow options
    trace_control_flow=True,
    trace_loops=True,
    trace_conditionals=True,
    # Execution path
    trace_execution_path=False,

    # Exception handling
    trace_exceptions=True,

    # Additional options
    ignored_functions=set(),
    max_history_length=5  # Keep last 5 values for history
)

enable_tracing("trace.txt")

"""

TRACE_LINES_TRACING = """from execution_tracer import enable_tracing
from execution_tracer.config import configure
from typing import List

configure(
    # Function tracing options
    trace_function_calls=False,     # Enable/disable all function tracing
    trace_function_returns=False,   # Track return values
    trace_function_arguments=False, # Track function arguments
    trace_function_timing=False,    # Measure execution time

    # Line tracing options
    trace_lines=True,  # Master switch for line tracing
    trace_all_lines=False,  # Only trace specific types of lines
    trace_assignment_lines=True,  # Trace assignments
    trace_operation_lines=True,  # Trace operations
    trace_import_lines=True,  # Skip imports
    trace_empty_lines=False,  # Skip empty lines
    trace_docstring_lines=False,  # Skip docstrings

    # Variable tracing options
    trace_variable_changes=False,
    trace_variable_types=False,
    trace_variable_values=False,
    trace_variable_history=False,  # Keep history of values
    trace_variable_references=False,  # Track references

    # Code context options
    trace_code_context=False,
    trace_surrounding_lines=False,
    context_lines_count=2,

    # Control flow options
    trace_control_flow=True,
    trace_loops=True,
    trace_conditionals=True,
    # Execution path
    trace_execution_path=False,

    # Exception handling
    trace_exceptions=False,

    # Additional options
    ignored_functions=set(),
    max_history_length=5  # Keep last 5 values for history
)

enable_tracing("trace.txt")

"""

TRACE_LINES_W_CONTEXT_TRACING = """from execution_tracer import enable_tracing
from execution_tracer.config import configure
from typing import List

configure(
    # Function tracing options
    trace_function_calls=False,     # Enable/disable all function tracing
    trace_function_returns=False,   # Track return values
    trace_function_arguments=False, # Track function arguments
    trace_function_timing=False,    # Measure execution time

    # Line tracing options
    trace_lines=True,  # Master switch for line tracing
    trace_all_lines=False,  # Only trace specific types of lines
    trace_assignment_lines=True,  # Trace assignments
    trace_operation_lines=True,  # Trace operations
    trace_import_lines=True,  # Skip imports
    trace_empty_lines=False,  # Skip empty lines
    trace_docstring_lines=False,  # Skip docstrings

    # Variable tracing options
    trace_variable_changes=False,
    trace_variable_types=False,
    trace_variable_values=False,
    trace_variable_history=False,  # Keep history of values
    trace_variable_references=False,  # Track references

    # Code context options
    trace_code_context=True,
    trace_surrounding_lines=True,
    context_lines_count=2,

    # Control flow options
    trace_control_flow=True,
    trace_loops=True,
    trace_conditionals=True,
    # Execution path
    trace_execution_path=False,

    # Exception handling
    trace_exceptions=False,

    # Additional options
    ignored_functions=set(),
    max_history_length=5  # Keep last 5 values for history
)

enable_tracing("trace.txt")

"""