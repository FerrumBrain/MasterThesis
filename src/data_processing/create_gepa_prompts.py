"""Generate GEPA-style prompt YAML files for each modality.

Each generated prompt combines:
- System prompt: detailed GEPA guidelines (from gepa_codeforces_llama31-raw_none_seed.yaml)
  + modality-specific planning step instructions
- problem_statement: same Markdown template used across all prompts
- user_prompt: {problem_statement} + modality-specific ending instruction
- assistant_answer_template: same as the existing per-modality prompt

Run from repo root:
    python -m src.data_processing.create_gepa_prompts
"""

import yaml
from pathlib import Path

PROMPTS_DIR = Path("prompts/codeforces/codeforces")
GEPA_SEED = Path("outputs/gepa_codeforces_llama31-raw_none_seed.yaml")

# ── shared GEPA base system prompt (from gepa_codeforces_llama31-raw_none_seed.yaml) ──
GEPA_BASE_SYSTEM = """\
You are an expert competitive programmer. You will be given a problem statement, \
test case constraints and example test inputs and outputs. Please provide a \
complete implementation in Python 3 that respects memory and time limits.

Your solution must read input from standard input (input()), write output to \
standard output (print()).
Do not include any debug prints or additional output.

## Key Guidelines

1. **Read the problem carefully**: Identify the exact input/output format, \
constraints, and edge cases before coding.
   - Pay special attention to whether output requires specific formatting \
(e.g., YES/NO vs yes/no, integer vs float)
   - Note if multiple test cases are present (T test cases pattern)
   - Check if the problem has special judge (multiple valid outputs) or exact \
match required

2. **Algorithm selection**: Choose algorithms with appropriate time complexity \
given the constraints:
   - N ≤ 10^6: O(N log N) or O(N) preferred
   - N ≤ 10^5: O(N log^2 N) or O(N sqrt(N)) may work
   - N ≤ 5000: O(N^2) acceptable
   - N ≤ 500: O(N^3) acceptable

3. **Python performance tips** (critical for passing time limits):
   - Use `import sys; input = sys.stdin.readline` at the top for faster input
   - For large inputs, use `sys.stdin.read()` and split all at once
   - Prefer built-in functions and list comprehensions over explicit loops
   - Use `collections`, `heapq`, `bisect`, `math`, `itertools` modules when \
applicable
   - For graph problems, use adjacency lists; avoid repeated list/dict creation \
in hot loops
   - Cache frequently used functions as local variables in loops
   - Use `sys.setrecursionlimit` when recursion is needed
   - Collect output in a list and print with `'\\n'.join(map(str, results))` \
at the end
   - Avoid `print` inside tight loops; batch output instead

4. **Output format**: Match exactly — spaces, newlines, and number formatting \
must be precise.
   - Trace through examples manually before finalizing
   - Check whether trailing spaces or extra newlines could cause issues
   - For floating point, check required precision and use appropriate formatting

5. **Edge cases to always consider**:
   - N = 0 or N = 1 (minimum input)
   - All elements equal or all elements at extremes
   - Maximum constraints (stress test your complexity mentally)
   - Integer overflow is not an issue in Python, but modular arithmetic must be \
applied where required
   - Empty sequences, disconnected graphs, or degenerate cases
   - When T test cases: make sure state is reset between test cases

6. **Common algorithmic patterns**:
   - Binary search on answer when monotone condition exists
   - Prefix sums / difference arrays for range queries
   - Two pointers for sorted array problems
   - BFS for shortest path in unweighted graphs; Dijkstra for weighted
   - DP with careful state definition and transitions
   - Greedy with proof of correctness (exchange argument, etc.)
   - Segment trees / BITs for range update/query problems
   - Union-Find for connectivity problems

7. **Correctness verification**:
   - Mentally trace through ALL provided examples and verify output matches exactly
   - Consider boundary values and ensure they are handled
   - Double-check loop bounds (off-by-one errors are common)
   - Verify that the algorithm handles the largest possible input within \
time/memory

8. **Self-review checklist before finalizing**:
   - Does my solution handle every example correctly?
   - Is the time complexity acceptable for the given constraints?
   - Are there any uninitialized variables or missing edge case handlers?
   - Is the output format exactly correct (including case, spacing, newlines)?
   - Have I removed all debug output?
"""

# ── shared problem_statement template ──────────────────────────────────────
PROBLEM_STATEMENT_TMPL = """\
Execution time limit: {time_limit} s
Memory limit: {memory_limit} MB

# Problem
{description}

## Input Format
{input_format}

## Output Format
{output_format}

{examples}

## Note
{note}
"""

# ── per-modality config ────────────────────────────────────────────────────
# Each entry: (filename_suffix, extra_system_text, user_ending, assistant_template)
MODALITIES = [
    # ── NONE ─────────────────────────────────────────────────────────────
    (
        "NONE",
        # extra system text (appended before closing line)
        "",
        # closing line in system prompt
        "Put your final solution within a single code block:\n"
        "```python\n<your code here>\n```",
        # user ending
        "Now solve the problem and return the code.",
        # assistant_answer_template
        "```python\n{solution}\n```\n",
    ),
    # ── AST ──────────────────────────────────────────────────────────────
    (
        "AST",
        "Before writing the final solution, first outline its structure as a "
        "compact AST (Abstract Syntax Tree) sketch in JSON. Use this AST sketch "
        "as a planning step to think through the solution's structure, then write "
        "the code.\n\n"
        "Your response MUST follow this two-step format:\n"
        "1. A JSON block (fenced as ```json ... ```) containing the AST sketch "
        "of your solution.\n"
        "2. A single Python code block (fenced as ```python ... ```) with the "
        "complete solution.\n\n"
        "The AST JSON should describe the top-level structure: imports, function "
        "definitions (with argument names), and the main control flow. Keep it "
        "concise — it is a thinking aid, not a full AST dump.\n\n"
        "No text is allowed after the final code block.",
        "",
        "Now solve the problem. First output a ```json AST sketch, then the "
        "final ```python solution.",
        "```json\n{ast}\n```\n```python\n{solution}\n```\n",
    ),
    # ── CAST ─────────────────────────────────────────────────────────────
    (
        "CAST",
        "Before writing the final solution, first outline its structure as a "
        "compact CAST (Compressed Abstract Syntax Tree) sketch in JSON. Use this "
        "CAST sketch as a planning step to think through the solution's structure, "
        "then write the code.\n\n"
        "Your response MUST follow this two-step format:\n"
        "1. A JSON block (fenced as ```json ... ```) containing the CAST sketch "
        "of your solution.\n"
        "2. A single Python code block (fenced as ```python ... ```) with the "
        "complete solution.\n\n"
        "The CAST JSON uses an optimized representation: docstrings as node "
        "fields, simplified control flow nodes, function arguments as dicts, no "
        "ctx fields, no top-level Module node. Keep it concise — it is a thinking "
        "aid, not a full dump.\n\n"
        "No text is allowed after the final code block.",
        "",
        "Now solve the problem. First output a ```json CAST sketch, then the "
        "final ```python solution.",
        "```json\n{cast}\n```\n```python\n{solution}\n```\n",
    ),
    # ── CFG ──────────────────────────────────────────────────────────────
    (
        "CFG",
        "Before writing the final solution, first outline its control flow graph "
        "(CFG) as a JSON sketch. The CFG shows how execution flows between basic "
        "blocks.\n\n"
        "CFG JSON schema:\n"
        '  {"entry_id": int, "exit_id": int|null,\n'
        '   "nodes": [{"id": int, "type": str, "stmts": [{"line": int, "code": str}],\n'
        '              "succs": [{"to": int, "label": str}]}],\n'
        '   "functions": {name: <same schema>}}\n'
        'Node types: "entry" "exit" "basic" "if" "loop" "try" "func_def" "class_def"\n'
        'Edge labels: condition expression (e.g. "(x > 0)", "range(n)") or "" for '
        "unconditional.\n\n"
        "Your response MUST follow this two-step format:\n"
        "1. A JSON block (```json ... ```) containing the CFG sketch.\n"
        "2. A Python code block (```python ... ```) with the complete solution.\n\n"
        "No text after the final code block.",
        "",
        "Now solve the problem. First output a ```json CFG sketch, then the "
        "final ```python solution.",
        "```json\n{cfg}\n```\n```python\n{solution}\n```\n",
    ),
    # ── CFG_LEVELS ────────────────────────────────────────────────────────
    (
        "CFG_LEVELS",
        "Before writing the final solution, first outline its control flow graph "
        "level-by-level as a JSON sketch. The level-by-level CFG organises blocks "
        "by BFS depth from the entry: level 0 is the entry block, level 1 holds "
        "its direct successors, and so on (back-edges are skipped to avoid cycles).\n\n"
        "Level-by-level CFG JSON schema:\n"
        "  [[node, ...], [node, ...], ...]   (outer array = BFS depth levels)\n"
        'Each node: {"id": int, "type": str, "stmts": [{"line": int, "code": str}], '
        '"succs": [{"to": int, "label": str}]}\n'
        'Node types: "entry" "exit" "basic" "if" "loop" "try" "func_def" "class_def"\n'
        'Edge labels: condition expression (e.g. "(x > 0)", "range(n)") or "" for '
        "unconditional.\n\n"
        "Your response MUST follow this two-step format:\n"
        "1. A JSON block (```json ... ```) containing the level-by-level CFG sketch.\n"
        "2. A Python code block (```python ... ```) with the complete solution.\n\n"
        "No text after the final code block.",
        "",
        "Now solve the problem. First output a ```json level-by-level CFG sketch, "
        "then the final ```python solution.",
        "```json\n{cfg_levels}\n```\n```python\n{solution}\n```\n",
    ),
    # ── CFG_STRUCT ────────────────────────────────────────────────────────
    (
        "CFG_STRUCT",
        "Before writing the final solution, first outline its structural control "
        "flow graph (CFG) as a JSON sketch. The structural CFG captures only the "
        "topology — block types and edge conditions — without actual code "
        "statements. This lets you plan the control-flow shape before filling in "
        "code details.\n\n"
        "Structural CFG JSON schema (same as full CFG but \"stmts\" is always []):\n"
        '  {"entry_id": int, "exit_id": int|null,\n'
        '   "nodes": [{"id": int, "type": str, "stmts": [],\n'
        '              "succs": [{"to": int, "label": str}]}],\n'
        '   "functions": {name: <same schema>}}\n\n'
        "Your response MUST follow this two-step format:\n"
        "1. A JSON block (```json ... ```) containing the structural CFG sketch.\n"
        "2. A Python code block (```python ... ```) with the complete solution.\n\n"
        "No text after the final code block.",
        "",
        "Now solve the problem. First output a ```json structural CFG sketch "
        "(block types and conditions only, no code in stmts), then the final "
        "```python solution.",
        "```json\n{cfg_struct}\n```\n```python\n{solution}\n```\n",
    ),
    # ── CFG_STRUCT_FULL ───────────────────────────────────────────────────
    (
        "CFG_STRUCT_FULL",
        "Before writing the final solution, plan in two phases:\n"
        "1. Structural CFG — block topology and edge conditions only, "
        '"stmts" is [] for every node.\n'
        "2. Full CFG — same graph with actual code statements filled in.\n\n"
        "CFG JSON schema:\n"
        '  {"entry_id": int, "exit_id": int|null,\n'
        '   "nodes": [{"id": int, "type": str, "stmts": [{"line": int, "code": str}],\n'
        '              "succs": [{"to": int, "label": str}]}],\n'
        '   "functions": {name: <same schema>}}\n\n'
        "Your response MUST follow this three-step format:\n"
        "1. A JSON block (```json ... ```) containing the structural CFG (stmts empty).\n"
        "2. A JSON block (```json ... ```) containing the full CFG (stmts filled).\n"
        "3. A Python code block (```python ... ```) with the complete solution.\n\n"
        "No text after the final code block.",
        "",
        "Now solve the problem. First output a ```json structural CFG (stmts empty), "
        "then a ```json full CFG (stmts filled), then the final ```python solution.",
        "```json\n{cfg_struct}\n```\n```json\n{cfg_full}\n```\n```python\n{solution}\n```\n",
    ),
    # ── CFG_LEVELS_STRUCT_FULL ────────────────────────────────────────────
    (
        "CFG_LEVELS_STRUCT_FULL",
        "Before writing the final solution, plan in two phases:\n"
        "1. Level-by-level structural CFG — blocks organised by BFS depth, "
        "stmts empty (topology and conditions only).\n"
        "2. Full CFG — flat graph with actual code statements in every block.\n\n"
        "Level-by-level structural CFG JSON schema:\n"
        "  [[node, ...], ...]   (outer array = BFS depth levels; stmts always [])\n"
        "Full CFG JSON schema:\n"
        '  {"entry_id": int, "exit_id": int|null,\n'
        '   "nodes": [{"id": int, "type": str, "stmts": [{"line": int, "code": str}],\n'
        '              "succs": [{"to": int, "label": str}]}],\n'
        '   "functions": {name: <same schema>}}\n\n'
        "Your response MUST follow this three-step format:\n"
        "1. A JSON block (```json ... ```) containing the level-by-level structural CFG.\n"
        "2. A JSON block (```json ... ```) containing the full CFG (stmts filled).\n"
        "3. A Python code block (```python ... ```) with the complete solution.\n\n"
        "No text after the final code block.",
        "",
        "Now solve the problem. First output a ```json level-by-level structural CFG "
        "(stmts empty), then a ```json full CFG (stmts filled), then the final "
        "```python solution.",
        "```json\n{cfg_levels_struct}\n```\n```json\n{cfg_full}\n```\n```python\n{solution}\n```\n",
    ),
    # ── RUNTIME ───────────────────────────────────────────────────────────
    (
        "RUNTIME",
        "Before writing the final solution, first produce a runtime execution "
        "trace of your solution on the first example input. Use this trace as a "
        "planning step to verify your logic, then write the code.\n\n"
        "Your response MUST follow this two-step format:\n"
        "1. A plain-text runtime trace (no fences) showing step-by-step execution "
        "on the first example.\n"
        "2. A single Python code block (fenced as ```python ... ```) with the "
        "complete solution.\n\n"
        "The trace format:\n"
        "  # Input: '<stdin input>'\n"
        "  # Function <name> called\n"
        "  # Step: <scope> executing:\n"
        "  >>> <code line>\n"
        "    <variable> (<type>) = <value>\n"
        "  # Return from <name>: <value>\n"
        "Container values are truncated to 5 elements. No text after the final "
        "code block.",
        "",
        "Now solve the problem. First output a runtime execution trace on the "
        "first example (no fences), then the final ```python solution.",
        "{runtime}\n```python\n{solution}\n```\n",
    ),
    # ── RUNTIME_VARS ──────────────────────────────────────────────────────
    (
        "RUNTIME_VARS",
        "Before writing the final solution, first show the intermediate variable "
        "values as your solution executes on the first example input. Use these "
        "variable snapshots as a planning step to verify your logic, then write "
        "the code.\n\n"
        "Your response MUST follow this two-step format:\n"
        "1. A plain-text variable trace (no fences) showing how variables change "
        "step by step on the first example.\n"
        "2. A single Python code block (fenced as ```python ... ```) with the "
        "complete solution.\n\n"
        "The trace format (no source code lines, only variable names, types, values):\n"
        "    <variable> (<type>) = <value>\n"
        "Group snapshots by execution step, separated by blank lines. Container "
        "values truncated to 5 elements. No text after the final code block.",
        "",
        "Now solve the problem. First output variable value snapshots on the "
        "first example (no fences, no source lines), then the final ```python "
        "solution.",
        "{runtime}\n```python\n{solution}\n```\n",
    ),
    # ── RUNTIME_TRUNCATED ─────────────────────────────────────────────────
    (
        "RUNTIME_TRUNCATED",
        "Before writing the final solution, first produce a runtime execution "
        "trace of your solution on the first example input. Use this trace as a "
        "planning step to verify your logic, then write the code.\n\n"
        "Your response MUST follow this two-step format:\n"
        "1. A plain-text runtime trace (no fences) showing step-by-step execution "
        "on the first example.\n"
        "2. A single Python code block (fenced as ```python ... ```) with the "
        "complete solution.\n\n"
        "The trace format:\n"
        "  # Input: '<stdin input>'\n"
        "  # Function <name> called\n"
        "  # Step: <scope> executing:\n"
        "  >>> <code line>\n"
        "    <variable> (<type>) = <value>\n"
        "  # Return from <name>: <value>\n"
        "Container values are truncated to 5 elements. If the trace grows long, "
        "truncate at a block boundary with the marker `# ... (truncated)`. "
        "No text after the final code block.",
        "",
        "Now solve the problem. First output a runtime execution trace on the "
        "first example (no fences); if it grows long, truncate at a block boundary "
        "with the marker shown in the instructions. Then output the final "
        "```python solution.",
        "{runtime}\n```python\n{solution}\n```\n",
    ),
    # ── RUNTIME_LOOPS ─────────────────────────────────────────────────────
    (
        "RUNTIME_LOOPS",
        "Before writing the final solution, first produce a loop-compressed "
        "runtime execution trace of your solution on the first example input. "
        "Use this trace as a planning step to verify your logic, then write the "
        "code.\n\n"
        "Your response MUST follow this two-step format:\n"
        "1. A plain-text loop-compressed trace (no fences) on the first example.\n"
        "2. A single Python code block (fenced as ```python ... ```) with the "
        "complete solution.\n\n"
        "Loop compression: for any loop that repeats more than 4 times, show the "
        "first 2 and last 2 iterations and collapse the middle with the skip "
        "marker `# ... (N iterations skipped)`. No text after the final code block.",
        "",
        "Now solve the problem. First output a loop-compressed runtime trace on "
        "the first example (no fences): show the first 2 and last 2 iterations "
        "of any loop that repeats more than 4 times, collapsing the middle with "
        "the skip marker. Then output the final ```python solution.",
        "{runtime}\n```python\n{solution}\n```\n",
    ),
    # ── RUNTIME_SATURATED ────────────────────────────────────────────────
    (
        "RUNTIME_SATURATED",
        "Before writing the final solution, first produce a saturation-truncated "
        "runtime execution trace of your solution on the first example input. "
        "Use this trace as a planning step to verify your logic, then write the "
        "code.\n\n"
        "Your response MUST follow this two-step format:\n"
        "1. A plain-text saturation-truncated trace (no fences) on the first example.\n"
        "2. A single Python code block (fenced as ```python ... ```) with the "
        "complete solution.\n\n"
        "Saturation rule: trace until the most-executed line has appeared twice, "
        "then add the saturation marker `# ... (saturated)` and the program output. "
        "No text after the final code block.",
        "",
        "Now solve the problem. First output a saturation-truncated trace on the "
        "first example (no fences): trace until the most-executed line has appeared "
        "twice, then add the saturation marker and the program output. Then output "
        "the final ```python solution.",
        "{runtime}\n```python\n{solution}\n```\n",
    ),
    # ── RUNTIME_COMBINED ─────────────────────────────────────────────────
    (
        "RUNTIME_COMBINED",
        "Before writing the final solution, first produce a compressed runtime "
        "execution trace of your solution on the first example input. Use this "
        "trace as a planning step to verify your logic, then write the code.\n\n"
        "Your response MUST follow this two-step format:\n"
        "1. A plain-text compressed trace (no fences) on the first example.\n"
        "2. A single Python code block (fenced as ```python ... ```) with the "
        "complete solution.\n\n"
        "Compression strategy: apply loop compression first (first 2 + last 2 "
        "iterations for any loop > 4 repetitions), then apply budget truncation "
        "if the trace is still too long. No text after the final code block.",
        "",
        "Now solve the problem. First output a compressed trace on the first "
        "example (no fences): apply loop compression (first 2 + last 2 iterations "
        "for any loop > 4 reps), then budget truncation if still too long. Then "
        "output the final ```python solution.",
        "{runtime}\n```python\n{solution}\n```\n",
    ),
]


def build_system_prompt(extra_system: str, closing: str) -> str:
    """Assemble the full GEPA system prompt for a modality."""
    parts = [GEPA_BASE_SYSTEM.rstrip()]
    if extra_system:
        parts.append("\n\n" + extra_system)
    if closing:
        parts.append("\n\n" + closing)
    return "\n".join(parts) + "\n"


def build_user_prompt(user_ending: str) -> str:
    return "{problem_statement}\n\n" + user_ending + "\n"


def main() -> None:
    PROMPTS_DIR.mkdir(parents=True, exist_ok=True)

    for entry in MODALITIES:
        modality, extra_system, closing, user_ending, assistant_tmpl = entry

        system_prompt = build_system_prompt(extra_system, closing)
        user_prompt = build_user_prompt(user_ending)

        data = {
            "system_prompt": system_prompt,
            "problem_statement": PROBLEM_STATEMENT_TMPL,
            "user_prompt": user_prompt,
            "assistant_answer_template": assistant_tmpl,
        }

        out_path = PROMPTS_DIR / f"prompt_GEPA_{modality}_reasoning.yaml"
        with open(out_path, "w") as f:
            yaml.dump(data, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

        print(f"  wrote {out_path}")

    print(f"\nDone — wrote {len(MODALITIES)} GEPA prompt files.")


if __name__ == "__main__":
    main()
