import ast as _ast
import os
import re
import subprocess
import sys
import tempfile
import textwrap

from configs.runtime_config.runtime_config import RuntimeConfig

# Wrapper function name — chosen to avoid clashing with user code
_WRAPPER_NAME = "__trace_entry__"


class RuntimeContextProvider:
    def __init__(self, config: RuntimeConfig):
        self.config = config
        self.tracer_path = os.path.join(os.path.dirname(__file__), '..', '..', 'runtime_executor')

    def _build_trace_preamble(self, trace_file_path):
        """
        Build the tracing preamble code that configures and enables the tracer.
        """
        return f"""import sys as __sys
from runtime_executor.execution_tracer import enable_tracing
from runtime_executor.execution_tracer.config import configure

configure(
    trace_function_calls={self.config.trace_function_calls},
    trace_function_returns={self.config.trace_function_returns},
    trace_function_arguments={self.config.trace_function_arguments},
    trace_function_timing={self.config.trace_function_timing},

    trace_lines={self.config.trace_lines},
    trace_all_lines={self.config.trace_all_lines},
    trace_assignment_lines={self.config.trace_assignment_lines},
    trace_operation_lines={self.config.trace_operation_lines},
    trace_import_lines={self.config.trace_import_lines},
    trace_empty_lines={self.config.trace_empty_lines},
    trace_docstring_lines={self.config.trace_docstring_lines},

    trace_variable_changes={self.config.trace_variable_changes},
    trace_variable_types={self.config.trace_variable_types},
    trace_variable_values={self.config.trace_variable_values},
    trace_variable_history={self.config.trace_variable_history},
    trace_variable_references={self.config.trace_variable_references},

    trace_code_context={self.config.trace_code_context},
    trace_surrounding_lines={self.config.trace_surrounding_lines},
    context_lines_count={self.config.context_lines_count},

    trace_control_flow={self.config.trace_control_flow},
    trace_loops={self.config.trace_loops},
    trace_conditionals={self.config.trace_conditionals},
    trace_execution_path={self.config.trace_execution_path},

    trace_exceptions={self.config.trace_exceptions},

    ignored_functions=set(),
    ignored_variables={{"enable_tracing", "configure", "__sys", "__inp", "__io", "input"}},
    max_history_length={self.config.max_history_length}
)

enable_tracing("{trace_file_path}")

"""

    @staticmethod
    def _wrap_code(code, stdin_input):
        """
        Wrap user code inside a function that receives input as a string.
        Replaces input() calls with reading lines from the string.
        """
        # Indent user code by 4 spaces to place it inside the wrapper function
        indented = textwrap.indent(code, "    ")

        wrapped = f"""def {_WRAPPER_NAME}(__inp):
    import io as __io
    class __Stdin(__io.StringIO):
        pass
    __stdin_obj = __Stdin(__inp)
    __stdin_obj.buffer = __io.BytesIO(__inp.encode())
    __sys.stdin = __stdin_obj
    input = lambda: __sys.stdin.readline().rstrip(chr(10))
{indented}

if __name__ == "__main__":
    {_WRAPPER_NAME}({stdin_input!r})
"""
        return wrapped

    @staticmethod
    def _postprocess_trace(trace_data, stdin_input):
        """
        Post-process the raw trace output:
        - Remove the first frame (wrapper function call)
        - Add input description header
        - Remove wrapper name prefix from step descriptions
        - Remove line numbers from step descriptions
        - Remove the wrapper's inp variable from variable listings
        - Remove the wrapper's return line
        """
        lines = trace_data.splitlines()
        result = []
        skip_block = False
        # Wrapper setup lines to filter (these are injected before user code)
        _setup_prefixes = ("import io as __io", "class __Stdin", "__stdin_obj", "__sys.stdin", "input = lambda:")

        # Add input description header
        result.append(f"# Input: {stdin_input!r}")

        for line in lines:
            # --- block-level skipping (wrapper call frame, error blocks, setup blocks) ---
            if line.startswith(f"# Function {_WRAPPER_NAME} called"):
                # Don't skip subsequent content — just drop the wrapper header line.
                # This lets module-level variable summaries (emitted at return) show through.
                continue
            if line.startswith(f"# Return from {_WRAPPER_NAME}:"):
                continue
            if line.startswith(f"# Variables at return from {_WRAPPER_NAME}:"):
                line = "# Module-level variables:"
            if line.startswith("# Function __Stdin") or line.startswith("# Step: __Stdin"):
                skip_block = True
                continue
            if line.startswith("# Return from __Stdin:"):
                continue
            # Filter lambda calls (e.g. the input = lambda: ... wrapper helper)
            if line.startswith("# Function <lambda>") or line.startswith("# Variables at return from <lambda>:"):
                skip_block = True
                continue
            if line.startswith("# Return from <lambda>:"):
                # End of lambda block — resume normal processing
                skip_block = False
                continue
            if line.startswith("# Error in tracer:"):
                skip_block = True
                continue
            if skip_block:
                is_real_step = (
                    (line.startswith("# Step:") or line.startswith("# Function"))
                    and not line.startswith("# Step: __Stdin")
                    and not line.startswith("# Function __Stdin")
                    and "->__Stdin" not in line
                )
                if is_real_step:
                    skip_block = False
                else:
                    continue

            # --- wrapper prefix cleanup ---
            line = line.replace(f"{_WRAPPER_NAME}->", "")
            line = re.sub(
                rf'# Step: {re.escape(_WRAPPER_NAME)} ',
                '# Step: <module> ',
                line
            )

            # --- detect and skip wrapper setup >>> lines (and their preceding # Step: header) ---
            if line.startswith(">>>"):
                stripped = line.lstrip("> ").strip()
                if stripped.startswith(_setup_prefixes):
                    # Remove the # Step: header we already appended for this block
                    while result and result[-1].startswith("# Step:"):
                        result.pop()
                    # Also remove any blank line before it
                    while result and not result[-1].strip():
                        result.pop()
                    skip_block = True
                    continue

            # --- remove line numbers: "executing line N:" -> "executing:" ---
            line = re.sub(r'executing line \d+:', 'executing:', line)

            # --- filter internal variables ---
            if re.match(r'\s+__inp\s+\(', line):
                continue
            if re.match(r'\s+__io\s+\(', line):
                continue
            if re.match(r'\s+__sys\s+\(', line):
                continue
            if re.match(r'\s+__stdin_obj\s+\(', line):
                continue
            if re.match(r'\s+__Stdin\s+\(', line):
                continue
            if re.match(r'\s+input\s+\((builtin_function_or_method|method)\)', line):
                continue
            # Filter out module-type variables (e.g., "  sys (module) = ...")
            if re.match(r'\s+\S+\s+\(module\)\s+=', line):
                continue

            # --- clean wrapper name from function repr strings ---
            line = line.replace(f"{_WRAPPER_NAME}.<locals>.", "")

            result.append(line)

        # Collapse consecutive blank lines
        cleaned = []
        for line in result:
            if not line.strip() and cleaned and not cleaned[-1].strip():
                continue
            cleaned.append(line)

        return "\n".join(cleaned)

    @staticmethod
    def _check_wrappable(code):
        """
        Return an error string if the code cannot be safely wrapped, else None.

        Two patterns break the wrapper:
        1. `from X import *` at module level — becomes a SyntaxError inside a function body.
        2. Module-level variable assignments that are then referenced via `global X` inside
           nested functions — the wrapper turns module-level scope into a function local scope,
           so the `global` lookup fails with NameError at runtime.
        """
        try:
            tree = _ast.parse(code)
        except SyntaxError:
            return None  # will fail normally during execution

        # Check for module-level star imports
        for node in tree.body:
            if isinstance(node, _ast.ImportFrom) and any(
                alias.name == '*' for alias in node.names
            ):
                return "module-level 'from X import *' cannot be placed inside a function wrapper"

        # Collect names assigned at module level (outside any function/class)
        def _extract_names(target) -> list[str]:
            if isinstance(target, _ast.Name):
                return [target.id]
            if isinstance(target, (_ast.Tuple, _ast.List)):
                names = []
                for elt in target.elts:
                    names.extend(_extract_names(elt))
                return names
            return []

        module_assigned: set[str] = set()
        for node in tree.body:
            if isinstance(node, _ast.Assign):
                for target in node.targets:
                    module_assigned.update(_extract_names(target))
            elif isinstance(node, _ast.AnnAssign):
                module_assigned.update(_extract_names(node.target))
            elif isinstance(node, _ast.AugAssign):
                module_assigned.update(_extract_names(node.target))

        # Collect names declared `global` inside any nested function/class
        global_in_funcs: set[str] = set()
        for node in tree.body:
            if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef, _ast.ClassDef)):
                for child in _ast.walk(node):
                    if isinstance(child, _ast.Global):
                        global_in_funcs.update(child.names)

        conflict = module_assigned & global_in_funcs
        if conflict:
            return (
                f"module-level variables {sorted(conflict)} are used with 'global' inside functions; "
                "wrapping would break the global scope lookup"
            )

        return None

    def extract_runtime_from_code(self, code, stdin_input=""):
        """
        Execute code with the tracer enabled and collect runtime trace data.

        Args:
            code: A string containing the Python code to trace
            stdin_input: Input to provide (e.g., test case input for competitive programming)

        Returns:
            A tuple of (trace_data, execution_status) where trace_data is the collected
            runtime trace string and execution_status is a dict with execution metadata
        """
        skip_reason = self._check_wrappable(code)
        if skip_reason:
            return "", {"success": False, "timeout": False, "error": f"skipped: {skip_reason}"}

        with tempfile.TemporaryDirectory() as tmpdir:
            trace_file = os.path.join(tmpdir, "trace.txt")
            code_file = os.path.join(tmpdir, "code.py")

            preamble = self._build_trace_preamble(trace_file)
            wrapped = self._wrap_code(code, stdin_input)
            full_code = preamble + wrapped

            with open(code_file, "w") as f:
                f.write(full_code)

            env = os.environ.copy()
            project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
            env["PYTHONPATH"] = project_root + os.pathsep + env.get("PYTHONPATH", "")
            # Strip PyCharm debugger env vars to avoid tracing noise
            for key in list(env.keys()):
                if key.startswith(("PYDEVD", "PYCHARM", "IDE_")):
                    del env[key]

            execution_status = {
                "success": False,
                "timeout": False,
                "error": None
            }

            try:
                result = subprocess.run(
                    [sys.executable, code_file],
                    capture_output=True,
                    text=True,
                    timeout=self.config.timeout,
                    cwd=tmpdir,
                    env=env
                )
                execution_status["success"] = result.returncode == 0
                if result.returncode != 0:
                    execution_status["error"] = result.stderr[:2000]
            except subprocess.TimeoutExpired:
                execution_status["timeout"] = True
                execution_status["error"] = f"Execution timed out after {self.config.timeout}s"

            trace_data = ""
            if os.path.exists(trace_file):
                with open(trace_file, "r") as f:
                    trace_data = f.read()

            trace_data = self._postprocess_trace(trace_data, stdin_input)

            # Append program output to trace data
            stdout_output = ""
            try:
                stdout_output = result.stdout if result.stdout else ""
            except (UnboundLocalError, AttributeError):
                pass
            if stdout_output:
                trace_data = trace_data.rstrip("\n") + "\n\n# Program Output:\n" + stdout_output.rstrip("\n") + "\n"

            return trace_data, execution_status
