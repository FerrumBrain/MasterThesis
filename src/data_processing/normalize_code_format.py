"""
Normalize Python source code to a consistent structural format.

Supported target formats (CodeFormat):
  - MAIN_GUARD:    def main(): ... ; if __name__ == "__main__": main()
  - MAIN_CALL:     def main(): ... ; main()
  - IF_NAME_MAIN:  if __name__ == "__main__": <all top-level code>
  - TOP_LEVEL:     all code at top level (unwrap main if present)
"""

import ast
import enum
import textwrap
from typing import Optional


class CodeFormat(enum.Enum):
    MAIN_GUARD = "main_guard"       # def main(): ... \n if __name__=="__main__": main()
    MAIN_CALL = "main_call"         # def main(): ... \n main()
    IF_NAME_MAIN = "if_name_main"   # if __name__=="__main__": <code>
    TOP_LEVEL = "top_level"         # everything at top level


def detect_format(source: str) -> Optional[CodeFormat]:
    """Detect which of the four formats the source code is in."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None

    body = tree.body
    if not body:
        return None

    func_defs = {
        node.name: node for node in body if isinstance(node, ast.FunctionDef)
    }

    # Check for if __name__ == "__main__" at top level
    name_main_block = _find_name_main_block(body)

    # Check if there's a single "main" function that gets called
    main_func = _find_main_func(func_defs, body)

    if main_func and name_main_block:
        # Pattern 1: def main(): ... ; if __name__=="__main__": main()
        if _block_is_single_call(name_main_block, main_func):
            return CodeFormat.MAIN_GUARD
    if main_func and not name_main_block:
        # Pattern 2: def main(): ... ; main()
        last = body[-1]
        if (isinstance(last, ast.Expr) and isinstance(last.value, ast.Call)
                and isinstance(last.value.func, ast.Name)
                and last.value.func.id == main_func):
            return CodeFormat.MAIN_CALL
    if name_main_block and not main_func:
        # Pattern 3: if __name__=="__main__": <code> (no main func wrapping)
        return CodeFormat.IF_NAME_MAIN

    # Pattern 4: general top-level
    return CodeFormat.TOP_LEVEL


def normalize_code(source: str, target: CodeFormat) -> str:
    """Convert source code to the target format. Returns original on failure."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source

    if not tree.body:
        return source

    current = detect_format(source)
    if current is None:
        return source
    if current == target:
        return source

    lines = source.splitlines(keepends=True)

    # Step 1: Extract components
    top_level_funcs, top_level_code = _extract_components(tree, lines)

    if not top_level_code.strip():
        return source  # nothing to restructure

    # Step 2: Rebuild in target format
    return _rebuild(top_level_funcs, top_level_code, target)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _find_name_main_block(body):
    """Return the If node for `if __name__ == "__main__"` or None."""
    for node in body:
        if isinstance(node, ast.If):
            test = node.test
            if isinstance(test, ast.Compare) and len(test.ops) == 1:
                if isinstance(test.ops[0], ast.Eq):
                    left = test.left
                    right = test.comparators[0] if test.comparators else None
                    if (_is_name_main(left, right) or _is_name_main(right, left)):
                        return node
    return None


def _is_name_main(a, b):
    """Check if a is __name__ and b is "__main__"."""
    return (isinstance(a, ast.Name) and a.id == "__name__"
            and isinstance(b, ast.Constant) and b.value == "__main__")


def _find_main_func(func_defs, body):
    """Find a 'main-like' function that is called at top level. Return its name or None."""
    # Look for a function whose name is called either bare or inside if __name__
    for name in func_defs:
        # Check if it's called at top level
        for node in body:
            if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id == name):
                return name
            if isinstance(node, ast.If):
                nm = _find_name_main_block([node])
                if nm is not None and _block_is_single_call(nm, name):
                    return name
    return None


def _block_is_single_call(if_node, func_name):
    """Check if an If block body is just a single call to func_name()."""
    if len(if_node.body) == 1:
        stmt = if_node.body[0]
        if (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Name)
                and stmt.value.func.id == func_name):
            return True
    return False


def _get_source_segment(lines, node):
    """Extract source lines for an AST node."""
    start = node.lineno - 1
    end = node.end_lineno
    return "".join(lines[start:end])


def _extract_components(tree, lines):
    """
    Extract:
      - top_level_funcs: source of all top-level function/class defs (preserved as-is)
      - top_level_code: the "executable" code (unwrapped from main func / if __name__ block)
    """
    body = tree.body
    func_defs = {}
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            func_defs[getattr(node, 'name', None)] = node

    main_func_name = _find_main_func(func_defs, body)
    name_main_block = _find_name_main_block(body)

    # Collect non-main function defs and class defs
    other_defs_src = []
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if getattr(node, 'name', None) == main_func_name:
                continue
            other_defs_src.append(_get_source_segment(lines, node))

    # Extract the executable code
    code_lines = []
    if main_func_name and main_func_name in func_defs:
        # Unwrap the main function body
        main_node = func_defs[main_func_name]
        main_body_src = _get_func_body_source(lines, main_node)
        code_lines.append(main_body_src)
    elif name_main_block:
        # Unwrap the if __name__ block
        block_body_src = _get_block_body_source(lines, name_main_block)
        code_lines.append(block_body_src)
    else:
        # Top-level code: everything that's not a def/class
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if node is name_main_block:
                continue
            code_lines.append(_get_source_segment(lines, node))

    top_level_funcs = "\n".join(other_defs_src)
    top_level_code = "\n".join(code_lines)
    return top_level_funcs, top_level_code


def _get_func_body_source(lines, func_node):
    """Get the dedented body of a function."""
    if not func_node.body:
        return ""
    first = func_node.body[0]
    last = func_node.body[-1]
    start = first.lineno - 1
    end = last.end_lineno
    body_src = "".join(lines[start:end])
    body_src = body_src.expandtabs(4)
    return textwrap.dedent(body_src)


def _get_block_body_source(lines, if_node):
    """Get the dedented body of an if block."""
    if not if_node.body:
        return ""
    first = if_node.body[0]
    last = if_node.body[-1]
    start = first.lineno - 1
    end = last.end_lineno
    body_src = "".join(lines[start:end])
    body_src = body_src.expandtabs(4)
    return textwrap.dedent(body_src)


def _rebuild(funcs_src: str, code_src: str, target: CodeFormat) -> str:
    """Rebuild source in the target format from components."""
    parts = []

    if funcs_src.strip():
        parts.append(funcs_src.rstrip("\n"))

    code_src = code_src.strip("\n")

    if target == CodeFormat.TOP_LEVEL:
        parts.append(code_src)

    elif target == CodeFormat.IF_NAME_MAIN:
        indented = textwrap.indent(code_src, "    ")
        parts.append('if __name__ == "__main__":\n' + indented)

    elif target == CodeFormat.MAIN_CALL:
        indented = textwrap.indent(code_src, "    ")
        parts.append("def main():\n" + indented)
        parts.append("main()")

    elif target == CodeFormat.MAIN_GUARD:
        indented = textwrap.indent(code_src, "    ")
        parts.append("def main():\n" + indented)
        parts.append('if __name__ == "__main__":\n    main()')

    return "\n\n".join(parts) + "\n"
