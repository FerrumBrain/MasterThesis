"""
Main tracer module that provides execution tracing functionality.
"""

import sys
import os
import sysconfig
import inspect
import atexit
from copy import deepcopy
import traceback
import typing
import types
import re
import ast
import linecache
from typing import Dict, List, Set, Any, Optional, Callable, TextIO, Tuple
from .config import current_config


def _safe_copy_locals(d):
    """Safely copy a dict of local variables, skipping unpicklable objects."""
    result = {}
    for k, v in d.items():
        try:
            result[k] = deepcopy(v)
        except Exception:
            result[k] = v
    return result


def _get_stdlib_paths():
    """Get paths for stdlib and site-packages directories."""
    paths = set()
    for name in ('stdlib', 'platstdlib', 'purelib', 'platlib'):
        p = sysconfig.get_path(name)
        if p:
            paths.add(os.path.realpath(p))
    # Also add the base prefix paths
    for base in (sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix):
        if base:
            paths.add(os.path.realpath(base))
    return paths


_STDLIB_PATHS = _get_stdlib_paths()


def _is_stdlib_or_site(filename):
    """Check if a filename belongs to stdlib or site-packages."""
    if not filename or filename.startswith('<'):
        return False
    real = os.path.realpath(filename)
    for p in _STDLIB_PATHS:
        if real.startswith(p + os.sep):
            return True
    return False

###############################################################################
# GLOBALS & CONSTANTS
###############################################################################

ALL_EVENTS: Set[str] = {"call", "line", "return", "exception"}
IGNORE_FRAME_EVENTS: Dict[str, Set[str]] = {
    "<listcomp>": {"line", "exception"},
    "trace_execution_internal": ALL_EVENTS,
    "flush_buffer": ALL_EVENTS,
    "enable_tracing": ALL_EVENTS,
    "configure": ALL_EVENTS,
    "print": ALL_EVENTS,
    "write": ALL_EVENTS,
    "flush": ALL_EVENTS,
}

# Add internal module prefixes to ignore
IGNORE_MODULE_PREFIXES = {
    'importlib.',
    'pkg_resources.',
    '_frozen_importlib',
    '_bootstrap',
    'zipimport',
    'encodings.',
    'abc.',
    'typing.',
    'collections.',
    'os.',
    'posixpath',
    'genericpath',
    'stat',
    're.',
    'sre_',
    'codecs',
    '_codecs',
    'io.',
    '_io.',
    'sys.'
}

# Type aliases for better readability
FrameVars = Dict[str, Any]
LineInfo = Tuple[int, FrameVars, str, bool, List[str]]
FrameLineMap = Dict[types.FrameType, LineInfo]
FrameVarsStack = Dict[types.FrameType, List[FrameVars]]

###############################################################################
# GLOBAL STATE
###############################################################################

PREV_VARS: FrameVarsStack = {}
CALL_STACK: List[str] = []
last_lines: FrameLineMap = {}
OUTPUT_BUFFER: List[str] = []
LINE_OFFSET: int = -1
DST_FILE: TextIO = sys.stderr
EXECUTION_PATH: List[str] = []  # Store execution path
CONTROL_FLOW_CACHE: Dict[str, Dict[int, str]] = {}  # Cache for control flow analysis

def analyze_control_flow(frame: types.FrameType) -> Optional[str]:
    """Analyze a line of code for control flow structures."""
    try:
        # Get the full source code of the function
        source = inspect.getsource(frame.f_code)
        cache_key = frame.f_code.co_name
        
        # Check if we've already analyzed this function
        if cache_key not in CONTROL_FLOW_CACHE:
            # Parse the entire function and analyze all lines
            tree = ast.parse(source)
            analyzer = ControlFlowAnalyzer()
            analyzer.visit(tree)
            CONTROL_FLOW_CACHE[cache_key] = analyzer.flow_points
        
        # Return the cached result for this line
        return CONTROL_FLOW_CACHE[cache_key].get(frame.f_lineno)
    except:
        return None

class ControlFlowAnalyzer(ast.NodeVisitor):
    def __init__(self):
        self.flow_points = {}
    
    def visit_For(self, node):
        self.flow_points[node.lineno] = "Loop statement (for)"
        self.generic_visit(node)
    
    def visit_While(self, node):
        self.flow_points[node.lineno] = "Loop statement (while)"
        self.generic_visit(node)
    
    def visit_If(self, node):
        self.flow_points[node.lineno] = "Conditional statement (if)"
        self.generic_visit(node)
    
    def visit_Try(self, node):
        self.flow_points[node.lineno] = "Exception handling (try)"
        self.generic_visit(node)
    
    def visit_With(self, node):
        self.flow_points[node.lineno] = "Context management (with)"
        self.generic_visit(node)

def custom_excepthook(exc_type, exc_value, exc_tb):
    """Custom exception hook to ensure exceptions are logged before program termination."""
    meaningful_errors = (AssertionError, ValueError, TypeError, RuntimeError)
    try:
        if current_config.trace_exceptions and issubclass(exc_type, meaningful_errors):
            # Log the full traceback, exception type, and message for meaningful errors only
            log("\n# Uncaught exception:")
            for line in traceback.format_exception(exc_type, exc_value, exc_tb, limit=None, chain=True):
                log(line.rstrip())
            
            # Ensure the buffer is flushed
            flush_buffer()
    except Exception as e:
        # If something goes wrong in our exception handling, log it but don't interfere
        log("\n# Error in tracer exception handling:")
        log(f"  {type(e).__name__}: {str(e)}")
        flush_buffer()
    finally:
        # Always call the original excepthook
        sys.__excepthook__(exc_type, exc_value, exc_tb)

###############################################################################
# MAIN TRACER FUNCTION
###############################################################################

def should_ignore_frame(frame: types.FrameType, event: str) -> bool:
    """Determine if a frame should be ignored based on various criteria."""
    # Ignore compiler-generated comprehension/generator frames
    if frame.f_code.co_name in ('<listcomp>', '<dictcomp>', '<setcomp>', '<genexpr>'):
        return True

    # Check if the function name is in our ignore list
    if frame.f_code.co_name in IGNORE_FRAME_EVENTS and event in IGNORE_FRAME_EVENTS[frame.f_code.co_name]:
        return True
        
    # Get the module name
    module_name = frame.f_globals.get('__name__', '')
    
    # Check if it's an internal module
    for prefix in IGNORE_MODULE_PREFIXES:
        if module_name.startswith(prefix):
            return True
            
    # Check if it's a built-in module
    if module_name in sys.builtin_module_names:
        return True

    # Check if the frame's file belongs to stdlib or site-packages
    filename = frame.f_code.co_filename
    if _is_stdlib_or_site(filename):
        return True

    return False

def trace_execution_internal(
    frame: types.FrameType,
    event: str,
    arg: Any
) -> Optional[Callable]:
    """
    The global tracer for sys.settrace.
    
    Args:
        frame: The current frame being traced
        event: The event type ('call', 'line', 'return', or 'exception')
        arg: Additional argument depending on the event type
        
    Returns:
        The next tracer function to use, or None to stop tracing
    """
    # Early exit if ignoring this frame
    if should_ignore_frame(frame, event):
        return

    # Check if we need to trace anything
    need_tracing = any([
        current_config.trace_lines,
        current_config.trace_variable_changes,
        current_config.trace_variable_types,
        current_config.trace_variable_values,
        current_config.trace_function_calls,
        current_config.trace_control_flow,
        current_config.trace_execution_path,
        current_config.trace_exceptions
    ])

    if not need_tracing:
        return None

    try:
        # Handle the event
        if event == "call" and current_config.trace_function_calls:
            _handle_call_event(frame)
        elif event == "line" and current_config.trace_lines:
            _handle_line_event(frame)
        elif event == "return" and current_config.trace_function_returns:
            _handle_return_event(frame, arg)
        elif event == "exception" and current_config.trace_exceptions:
            _handle_exception_event(frame, arg)
            
        # If this is the top-level frame or we have an exception, flush the buffer
        if len(CALL_STACK) <= 1 or event == "exception":
            flush_buffer()
            
    except Exception as e:
        # If something goes wrong in our tracing code, log it but don't interfere with the program
        if current_config.trace_exceptions:
            log("\n# Error in tracer:")
            log(f"  {type(e).__name__}: {str(e)}")
            flush_buffer()

    return trace_execution_internal

def _handle_call_event(frame: types.FrameType) -> None:
    """Handle a function call event."""
    if not current_config.trace_function_calls:
        return

    caller_frame = frame.f_back
    if caller_frame and caller_frame in last_lines:
        maybe_print_line_before_call(caller_frame)

    CALL_STACK.append(frame.f_code.co_name)
    
    if current_config.trace_execution_path:
        EXECUTION_PATH.append(f"Entering function: {frame.f_code.co_name}")
    
    if current_config.trace_function_arguments:
        log_function_called(frame)
    else:
        log(f"# Function {frame.f_code.co_name} called")
        
    last_lines[frame] = (-1, {}, "", False, [])

def _is_import_line(frame: types.FrameType) -> bool:
    """Check if the current line is an import statement."""
    try:
        src_lines = inspect.getsource(frame.f_code).splitlines()
        offset = frame.f_lineno - frame.f_code.co_firstlineno
        if 0 <= offset < len(src_lines):
            line_text = src_lines[offset].strip()
            return line_text.startswith('import ') or line_text.startswith('from ')
    except (OSError, IndexError):
        pass
    return False

def _handle_line_event(frame: types.FrameType) -> None:
    """Handle a line execution event."""
    # Skip if no tracing is enabled
    if not any([
        current_config.trace_variable_changes,
        current_config.trace_variable_types,
        current_config.trace_variable_values,
        current_config.trace_function_calls,
        current_config.trace_control_flow,
        current_config.trace_execution_path,
        current_config.trace_exceptions
    ]):
        return

    # Skip import lines if not tracing them
    if not current_config.trace_import_lines and _is_import_line(frame):
        return

    try:
        # Check if this is a control flow line BEFORE recording or printing anything
        flow_type = analyze_control_flow(frame)
        if flow_type and current_config.trace_control_flow:
            # Skip if specific type of control flow is disabled
            if (flow_type.startswith("Loop") and not current_config.trace_loops) or \
               (flow_type.startswith("Conditional") and not current_config.trace_conditionals):
                return
    except:
        pass

    # Only proceed with recording and printing if we should trace this line
    maybe_print_line_after_return(frame, final_line=False)
    record_pending_line(frame)
    
    try:
        line_text = inspect.getsource(frame.f_code).splitlines()[frame.f_lineno - frame.f_code.co_firstlineno].strip()
        
        # Handle control flow tracing - only if enabled
        if flow_type and current_config.trace_control_flow:
            log(f"\n# Control flow: {flow_type}")
            log(f">>> {line_text}\n")
        
        # Track execution path independently of control flow
        if current_config.trace_execution_path:
            EXECUTION_PATH.append(f"Line {frame.f_lineno}: {line_text}")
            
        # If this is a try/except block, we need to ensure we capture any exceptions
        if line_text.strip().startswith(('try:', 'except ', 'finally:', 'raise ')):
            if current_config.trace_exceptions:
                log(f"\n# Control flow: Exception handling")
                log(f">>> {line_text}\n")
                # Flush buffer to ensure we capture the context
                flush_buffer()
    except:
        pass

def _handle_return_event(frame: types.FrameType, arg: Any) -> None:
    """Handle a function return event."""
    if not current_config.trace_function_returns:
        return

    maybe_print_line_after_return(frame, final_line=True)
    
    # Log return value and timing if enabled
    if current_config.trace_function_timing and '__call_time__' in frame.f_locals:
        import time
        elapsed = time.time() - frame.f_locals['__call_time__']
        log(f"# Return from {frame.f_code.co_name} (took {elapsed:.6f}s): {format_value(arg)}")
    else:
        log(f"# Return from {frame.f_code.co_name}: {format_value(arg)}")
    
    if current_config.trace_execution_path:
        EXECUTION_PATH.append(f"Exiting function: {frame.f_code.co_name}")
    
    if CALL_STACK:
        CALL_STACK.pop()
    if len(CALL_STACK) == 0:
        if current_config.trace_execution_path:
            log_execution_path()
        # Flush the buffer before disabling tracing
        flush_buffer()
        sys.settrace(None)
    if frame in last_lines:
        del last_lines[frame]

def _handle_exception_event(frame: types.FrameType, arg: Tuple[type, BaseException, types.TracebackType]) -> None:
    """Handle an exception event."""
    exc_type, exc_value, exc_tb = arg
    meaningful_errors = (AssertionError, ValueError, TypeError, RuntimeError)
    
    try:
        if current_config.trace_exceptions and issubclass(exc_type, meaningful_errors):
            # Log the full traceback, exception type, and message for meaningful errors only
            log("\n# Exception occurred:")
            for line in traceback.format_exception(exc_type, exc_value, exc_tb, limit=None, chain=True):
                log(line.rstrip())
            
            # Ensure the buffer is flushed immediately
            flush_buffer()
    except Exception as e:
        # If something goes wrong in our exception handling, log it but don't interfere
        log("\n# Error in tracer exception handling:")
        log(f"  {type(e).__name__}: {str(e)}")
        flush_buffer()
    finally:
        # Clean up the call stack
        if CALL_STACK and CALL_STACK[-1] == frame.f_code.co_name:
            CALL_STACK.pop()
        if frame in last_lines:
            del last_lines[frame]

###############################################################################
# HELPER FUNCTIONS
###############################################################################

def log(msg: str) -> None:
    """Add a message to the output buffer."""
    OUTPUT_BUFFER.append(msg)

def print_variables(vars: typing.Iterable[Tuple[str, Any]]) -> None:
    """Print a list of variable name-value pairs."""
    if not (current_config.trace_variable_changes or 
            current_config.trace_variable_types or 
            current_config.trace_variable_values):
        return
        
    try:
        for var_name, var_value in vars:
            if var_name in current_config.ignored_variables:
                continue
            if var_name.startswith('__') and var_name.endswith('__'):
                continue
                
            output = f"  {var_name}"
            if current_config.trace_variable_types:
                output += f" ({type(var_value).__name__})"
            if current_config.trace_variable_values:
                formatted_value = format_value(var_value)
                output += f" = {formatted_value}"
            elif current_config.trace_variable_changes:
                output += " = <value changed>"
                
            # Add variable history if enabled
            if current_config.trace_variable_history:
                frame = inspect.currentframe().f_back
                history = PREV_VARS.get(frame, [])
                if len(history) > 1:  # Only show history if there are previous values
                    prev_values = []
                    for entry in history[:-1]:  # Skip the current value
                        if var_name in entry:
                            prev_values.append(format_value(entry[var_name]))
                    if prev_values:
                        output += f"\n    History: {' -> '.join(prev_values)}"
                        
            # Add variable references if enabled
            if current_config.trace_variable_references:
                frame = inspect.currentframe().f_back
                refs = []
                try:
                    # Check for references in local variables
                    for name, value in frame.f_locals.items():
                        if name != var_name and value is var_value and name not in ('var_value', 'old_value'):
                            refs.append(name)
                    if refs:
                        output += f"\n    Referenced by: {', '.join(refs)}"
                except:
                    pass
                
            log(output)
    except Exception as e:
        log(f"  Error printing variables: {type(e).__name__}: {str(e)}")

def format_value(value: Any) -> str:
    """
    Format a value for output, with special handling for strings.
    
    Args:
        value: The value to format
        
    Returns:
        A formatted string representation of the value
    """
    try:
        if value is None:
            return 'None'
            
        if isinstance(value, str):
            str_repr = repr(value)
            if len(value) > 20:
                # For long strings, show first 20 chars and last 5 chars
                return f"{str_repr[:20]}...{str_repr[-6:]}"
            else:
                # For short strings, show full representation
                return str_repr
                
        if isinstance(value, (list, tuple, set)):
            # Limit collection size
            items = list(value)
            if len(items) > 5:
                items = items[:5] + ['...']
            return repr(items)

        if isinstance(value, dict):
            # Limit dict size
            keys = list(value.keys())
            if len(keys) > 5:
                truncated = {k: value[k] for k in keys[:5]}
                return repr(truncated)[:-1] + ", '...': '...'}"
            return repr(value)
            
        # For other types, use standard repr with address removed
        res = repr(value)
        res = re.sub(r' at 0x[0-9a-f]+', '', res)
        
        # Truncate if too long
        if len(res) > current_config.max_value_length:
            return res[:current_config.max_value_length] + '...'
            
        return res
    except Exception as e:
        return f"<error formatting value: {str(e)}>"

def log_function_called(frame: types.FrameType) -> None:
    """Log information about a function call."""
    fn_name = frame.f_code.co_name
    
    if current_config.trace_function_timing:
        import time
        frame.f_locals['__call_time__'] = time.time()
    
    if current_config.trace_variable_changes or current_config.trace_variable_types or current_config.trace_variable_values:
        arg_info = inspect.getargvalues(frame)
        local_vars = _safe_copy_locals(arg_info.locals)
        log(f"# Function {fn_name} called with arguments:")
        print_variables(local_vars.items())

        if frame not in PREV_VARS:
            PREV_VARS[frame] = [dict(local_vars) if current_config.trace_variable_values else {}]
    else:
        log(f"# Function {fn_name} called")

def extract_slice_expressions(line: str) -> List[str]:
    """
    Find all slice-like expressions in a line of code.
    
    Args:
        line: The line of code to analyze
        
    Returns:
        A list of slice expressions found in the line
    """
    pattern = re.compile(
        r'\[((?:[^\[\]]|\[[^\[\]]*\])+:'
        r'(?:[^\[\]]|\[[^\[\]]*\])*)\]'
    )
    return pattern.findall(line)

def evaluate_expression(expr: str, globals_dict: dict, locals_dict: dict) -> Any:
    """
    Safely evaluate a Python expression.
    
    Args:
        expr: The expression to evaluate
        globals_dict: Global variables for evaluation
        locals_dict: Local variables for evaluation
        
    Returns:
        The evaluated result or "unknown" if evaluation fails
    """
    try:
        return eval(expr, globals_dict, locals_dict)
    except Exception:
        return "unknown"

def compute_slice(slice_expr: str, globals_dict: dict, locals_dict: dict) -> Optional[str]:
    """
    Compute the actual values in a slice expression.
    
    Args:
        slice_expr: The slice expression to compute
        globals_dict: Global variables for evaluation
        locals_dict: Local variables for evaluation
        
    Returns:
        A string representation of the computed slice or None if invalid
    """
    parts = slice_expr.split(':')
    if len(parts) == 2:
        start_expr, stop_expr = parts
        start_expr, stop_expr = start_expr.strip(), stop_expr.strip()
        start_val = evaluate_expression(start_expr, globals_dict, locals_dict) if start_expr else ""
        stop_val = evaluate_expression(stop_expr, globals_dict, locals_dict) if stop_expr else ""
        return f"[{start_val}:{stop_val}]"
    elif len(parts) == 3:
        start_expr, stop_expr, step_expr = parts
        start_expr, stop_expr, step_expr = start_expr.strip(), stop_expr.strip(), step_expr.strip()
        start_val = evaluate_expression(start_expr, globals_dict, locals_dict) if start_expr else ""
        stop_val = evaluate_expression(stop_expr, globals_dict, locals_dict) if stop_expr else ""
        step_val = evaluate_expression(step_expr, globals_dict, locals_dict) if step_expr else ""
        return f"[{start_val}:{stop_val}:{step_val}]"
    return None

def get_context_lines(frame: types.FrameType, line_no: int) -> List[str]:
    """Get the surrounding context lines for a given line number."""
    if not current_config.trace_code_context or not current_config.trace_surrounding_lines:
        return []
        
    try:
        # Get the source code and find the function definition
        source = inspect.getsource(frame.f_code)
        lines = source.splitlines()
        
        # Find the actual line offset within the function
        # This accounts for decorators and function definition
        actual_offset = -1
        for i, line in enumerate(lines):
            if line.strip().startswith(('def ', 'async def ')):
                actual_offset = i
                break
        
        if actual_offset == -1:
            return []
            
        # Calculate the real line offset within the function body
        func_line_no = line_no - frame.f_code.co_firstlineno
        body_offset = func_line_no + 1  # +1 to skip the function definition
        
        # Calculate the range of lines to show
        start = max(actual_offset + 1, body_offset - current_config.context_lines_count)  # Start after def line
        end = min(len(lines), body_offset + current_config.context_lines_count + 1)
        
        context_lines = []
        for i in range(start, end):
            if i != body_offset:  # Don't include the current line
                line_text = lines[i].rstrip('\n')
                # Calculate the actual line number in the file
                rel_line_no = i - actual_offset + frame.f_code.co_firstlineno - 1
                context_lines.append(f"  # Line {rel_line_no}: {line_text}")
        return context_lines
    except Exception as e:
        return []

def record_pending_line(frame: types.FrameType) -> None:
    """Record information about a line that's about to be executed."""
    # Skip if no tracing is enabled
    if not any([
        current_config.trace_lines,
        current_config.trace_variable_changes,
        current_config.trace_variable_types,
        current_config.trace_variable_values,
        current_config.trace_function_calls,
        current_config.trace_control_flow,
        current_config.trace_execution_path,
        current_config.trace_exceptions
    ]):
        return

    line_no = frame.f_lineno
    try:
        src_lines = inspect.getsource(frame.f_code).splitlines()
        offset = line_no - frame.f_code.co_firstlineno
    except OSError:
        src_lines = []
        offset = -1

    if 0 <= offset < len(src_lines):
        line_text = src_lines[offset].strip()
        
        # Get context lines
        context_lines = get_context_lines(frame, line_no)
        
        # Get slice expressions
        additional_lines = []
        slice_exprs = extract_slice_expressions(line_text)
        for expr in slice_exprs:
            computed_slice = compute_slice(expr, {}, _safe_copy_locals(frame.f_locals))
            if f"[{expr}]".replace(" ", "") != computed_slice.replace(" ", ""):
                additional_lines.append(f"  [{expr}] = {computed_slice}")
                
        # Add context lines to additional_lines
        if context_lines:
            additional_lines.extend([""] + context_lines)  # Add blank line before context
        
        # Store variable history if enabled
        if current_config.trace_variable_history:
            current_locals = frame.f_locals
            if frame not in PREV_VARS:
                PREV_VARS[frame] = []
            
            # Create a new history entry
            history_entry = {}
            
            # Keep track of variable history
            for var_name, var_value in current_locals.items():
                if var_name in current_config.ignored_variables:
                    continue
                if var_name.startswith('__') and var_name.endswith('__'):
                    continue
                    
                # Store the current value
                history_entry[var_name] = var_value
                
            # Add the new history entry
            PREV_VARS[frame].append(history_entry)
            
            # Trim history if it exceeds max length
            if len(PREV_VARS[frame]) > current_config.max_history_length:
                PREV_VARS[frame].pop(0)
        
        last_lines[frame] = (line_no, dict(frame.f_locals) if current_config.trace_variable_values else {}, line_text, False, additional_lines)
    else:
        last_lines[frame] = (-1, {}, "", False, [])

def maybe_print_line_before_call(caller_frame: types.FrameType) -> None:
    """Print a pending line before a function call if needed."""
    # Skip if no tracing is enabled
    if not any([
        current_config.trace_variable_changes,
        current_config.trace_variable_types,
        current_config.trace_variable_values,
        current_config.trace_function_calls,
        current_config.trace_control_flow,
        current_config.trace_execution_path,
        current_config.trace_exceptions
    ]):
        return

    if caller_frame not in last_lines:
        return
    line_no, prev_locals, line_text, printed_before, additional_lines = last_lines[caller_frame]
    if line_no == -1 or printed_before:
        return

    call_hierarchy = "->".join(CALL_STACK)
    
    # Print context header if we have context lines
    if current_config.trace_code_context and current_config.trace_surrounding_lines:
        context_lines = [line for line in additional_lines if line.startswith("  # Line ")]
        if context_lines:
            log("\n# Code context:")
            for line in context_lines:
                log(line)
    
    log(f"\n# Step: {call_hierarchy} executing line {line_no + LINE_OFFSET}:")
    log(f">>> {line_text}")
    
    # Print non-context additional lines
    for line in additional_lines:
        if not line.startswith("  # Line ") and line.strip():
            log(line)
            
    last_lines[caller_frame] = (line_no, prev_locals, line_text, True, additional_lines)

def maybe_print_line_after_return(frame: types.FrameType, final_line: bool = False) -> None:
    """Print a line after a function returns if needed."""
    # Skip if no tracing is enabled
    if not any([
        current_config.trace_variable_changes,
        current_config.trace_variable_types,
        current_config.trace_variable_values,
        current_config.trace_function_calls,
        current_config.trace_control_flow,
        current_config.trace_execution_path,
        current_config.trace_exceptions
    ]):
        return

    if frame not in last_lines:
        return

    line_no, prev_locals, line_text, printed_before, additional_lines = last_lines[frame]
    if line_no == -1:
        # No pending line was recorded (e.g. trace_lines=False).
        # On final return, still emit a variable summary so callers can surface
        # module-level variables for flat programs.
        if final_line and (current_config.trace_variable_changes or
                           current_config.trace_variable_types or
                           current_config.trace_variable_values):
            current_locals = frame.f_locals
            var_stack = PREV_VARS.setdefault(frame, [])
            top_dict = var_stack[-1] if var_stack else {}
            summary_vars = []
            for var_name, var_value in current_locals.items():
                if var_name in current_config.ignored_variables:
                    continue
                if var_name.startswith('__') and var_name.endswith('__'):
                    continue
                old_value = top_dict.get(var_name, None)
                if old_value != var_value or var_name in frame.f_code.co_varnames:
                    summary_vars.append((var_name, var_value))
            if summary_vars:
                log(f"\n# Variables at return from {frame.f_code.co_name}:")
                print_variables(summary_vars)
        return

    changed_vars = []
    if current_config.trace_variable_changes or current_config.trace_variable_types or current_config.trace_variable_values:
        current_locals = frame.f_locals
        var_stack = PREV_VARS.setdefault(frame, [])
        if not var_stack:
            var_stack.append({})

        top_dict = var_stack[-1]

        # Identify changed variables, including function arguments and loop variables
        for var_name, var_value in current_locals.items():
            if var_name in current_config.ignored_variables:
                continue
            if var_name.startswith('__') and var_name.endswith('__'):
                continue  # Skip Python special variables
            old_value = top_dict.get(var_name, None)
            if old_value != var_value or var_name in frame.f_code.co_varnames:
                changed_vars.append((var_name, var_value))
                try:
                    top_dict[var_name] = deepcopy(var_value)
                except Exception:
                    top_dict[var_name] = var_value

    if final_line or changed_vars or not printed_before:
        call_hierarchy = "->".join(CALL_STACK)
        
        # Print context header if we have context lines
        if current_config.trace_code_context and current_config.trace_surrounding_lines:
            context_lines = [line for line in additional_lines if line.startswith("  # Line ")]
            if context_lines:
                log("\n# Code context:")
                for line in context_lines:
                    log(line)
        
        log(f"\n# Step: {call_hierarchy} executing line {line_no + LINE_OFFSET}:")
        log(f">>> {line_text}")
        
        # Print non-context additional lines
        for line in additional_lines:
            if not line.startswith("  # Line ") and line.strip():
                log(line)
                
        print_variables(changed_vars)

    last_lines[frame] = (line_no, dict(current_locals) if current_config.trace_variable_values else {}, line_text, True, [])

def log_execution_path() -> None:
    """Log the current execution path if enabled."""
    if current_config.trace_execution_path and EXECUTION_PATH:
        log("\n# Execution path:")
        for step in EXECUTION_PATH:
            log(f"  {step}")
        log("") 

def flush_buffer() -> None:
    """Flush the output buffer to the destination file."""
    global DST_FILE, OUTPUT_BUFFER
    if DST_FILE and not DST_FILE.closed and OUTPUT_BUFFER:
        print("\n".join(OUTPUT_BUFFER), file=DST_FILE, flush=True)
        DST_FILE.flush()  # Force flush to disk
        OUTPUT_BUFFER = []  # Clear the buffer

def enable_tracing(dst: str = "<stderr>") -> None:
    """
    Enable execution tracing.
    
    Args:
        dst: Destination file path or "<stderr>" for standard error output
    """
    global DST_FILE, OUTPUT_BUFFER
    # Close any existing file
    if DST_FILE and DST_FILE is not sys.stderr and not DST_FILE.closed:
        DST_FILE.close()
    
    # Clear the buffer
    OUTPUT_BUFFER = []
    
    # Open new file or use stderr
    if dst != "<stderr>":
        DST_FILE = open(dst, "w", buffering=1)  # Line buffered
    else:
        DST_FILE = sys.stderr
    
    # Set up tracing
    sys.settrace(trace_execution_internal)
    sys.excepthook = custom_excepthook
    atexit.register(flush_buffer)

def log_execution_path() -> None:
    """Log the current execution path if enabled."""
    if current_config.trace_execution_path and EXECUTION_PATH:
        log("\n# Execution path:")
        for step in EXECUTION_PATH:
            log(f"  {step}")
        log("") 