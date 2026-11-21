# Runtime Tracer Project

A powerful and detailed Python execution tracer that provides comprehensive insights into program execution, including function calls, variable changes, and line-by-line execution tracking. Also ML experiments around it

## Features

- Detailed function call tracking with argument logging
- Line-by-line execution monitoring
- Variable change detection and logging
- Exception tracking with full traceback
- Slice expression evaluation and logging
- Customizable output destination
- Clean and formatted output
- Highly configurable tracing options

## Basic Usage

```python
from execution_tracer import enable_tracing
from execution_tracer.config import configure

# Enable tracing to stderr (default)
enable_tracing()

# Or enable tracing to a file
enable_tracing("output.log")

# Your code here
def example_function(x, y):
    z = x + y
    return z

result = example_function(5, 3)
```

## Configuration Options

The tracer is highly configurable. Here are the available configuration options grouped by category:

### Function Tracing
```python
configure(
    # Function tracing options
    trace_function_calls=True,     # Enable/disable all function tracing
    trace_function_returns=True,   # Track return values
    trace_function_arguments=True, # Track function arguments
    trace_function_timing=True,    # Measure execution time
    
    # Ignore specific functions
    ignored_functions={
        'debug_print',      # Ignore debug functions
        'logging_function', # Ignore logging
        '_internal_helper'  # Ignore internal helpers
    }
)
```

### Variable Tracing
```python
configure(
    # Variable tracing options
    trace_variable_changes=True,  # Track all variable changes
    trace_variable_types=True,    # Track variable types
    trace_variable_values=True,   # Store actual values
    
    # Ignore specific variables
    ignored_variables={
        '_temp',    # Ignore temporary variables
        '_cache',   # Ignore cache variables
        'debug_var' # Ignore debug variables
    },
    
    # Limit value storage
    max_value_length=1000  # Truncate long values
)
```

### Code Context
```python
configure(
    # Code context options
    trace_code_context=True,      # Store code context
    trace_surrounding_lines=True, # Store surrounding lines
    context_lines_count=2,        # Number of context lines to store
)
```

### Control Flow
```python
configure(
    # Control flow options
    trace_control_flow=True,   # Track all control flow statements
    trace_loops=True,          # Track loop structures
    trace_conditionals=True,   # Track conditional statements
)
```

### Performance and Memory
```python
configure(
    # Performance options
    max_trace_depth=5,          # Limit call stack depth
    trace_variable_values=False, # Only store types, not values
    trace_surrounding_lines=False, # Don't store context
)
```

## Common Configuration Presets

### Minimal Tracing (Performance Focus)
```python
configure(
    trace_variable_changes=False,
    trace_function_timing=False,
    trace_code_context=False,
    trace_surrounding_lines=False,
    trace_control_flow=False,
    trace_execution_path=False
)
```

### Debug Mode (Maximum Information)
```python
configure(
    trace_variable_changes=True,
    trace_variable_values=True,
    trace_function_timing=True,
    trace_code_context=True,
    trace_surrounding_lines=True,
    context_lines_count=3,
    trace_control_flow=True,
    trace_exceptions=True,
    max_value_length=10000
)
```

### Type Analysis Mode
```python
configure(
    trace_variable_values=False,  # Don't store values
    trace_variable_types=True,    # Only track types
    trace_function_arguments=True,
    trace_function_returns=True,
    trace_code_context=False,
    trace_control_flow=False
)
```

### Performance Analysis Mode
```python
configure(
    trace_function_timing=True,
    trace_function_calls=True,
    trace_execution_path=True,
    trace_variable_changes=False,
    trace_code_context=False
)
```

## Output Examples

### Function Call Tracing
```
# Function example_function called with arguments:
  x = 5
  y = 3
# Step: example_function executing line 1:
>>> z = x + y
  z = 8
# Return from example_function: 8
```

### Variable Change Tracing
```
# Variable change at line 12:
  old: x = None (NoneType)
  new: x = 5 (int)
```

### Control Flow Tracing
```
# Control flow at line 15:
>>> if x > 0:  # Conditional statement
  Branch taken: True
```

## Experiments

All experiment are in Experiment folder. 
1. Add your ```TOGETHER_API``` key to ```.env``` file
2. Launch scripts sequentially (from 1 to 5)