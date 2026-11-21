"""
CFG (Control Flow Graph) context provider for Python source code.

Uses py2cfg (https://py2cfg.readthedocs.io) to build the control flow graph,
then serializes it to the same JSON schema as before.

Output schema
-------------
  cfg_data        — full graph (JSON string)
    {
      "entry_id": int,
      "exit_id":  int | null,           # first final block id, or null
      "stats":    {"n_blocks": int, "n_edges": int, "has_loops": bool, "has_try": bool},
      "nodes":    [{"id": int, "type": str,
                    "stmts": [{"line": int|null, "code": str}],
                    "succs": [{"to": int, "label": str}]}, ...],
      "functions": {name: <same schema>, ...}   # only when expand_functions=True
    }

  cfg_levels_data — BFS level list (back-edges skipped, JSON string)
    [[node_dict, ...], ...]

Node type is inferred from the last statement in the block:
  "entry"     — the block identified as entry by py2cfg
  "exit"      — a block with no successors (finalblock)
  "if"        — last stmt is ast.If or ast.Match
  "loop"      — last stmt is ast.For or ast.While
  "try"       — last stmt is ast.Try / TryStar
  "func_def"  — last stmt is ast.FunctionDef / AsyncFunctionDef
  "class_def" — last stmt is ast.ClassDef
  "basic"     — everything else

Edge labels are the exitcase expression strings produced by py2cfg
(e.g. "(x > 0)", "(x <= 0)", "range(x)", "").
"""

from __future__ import annotations

import ast
import json
import textwrap
from collections import deque

from py2cfg import CFGBuilder
from py2cfg.model import CFG

from configs.cfg_config.cfg_config import CFGConfig


# ── Block-type inference ──────────────────────────────────────────────────────

_IF_TYPES    = (ast.If,)
_LOOP_TYPES  = (ast.For, ast.While)
_TRY_TYPES   = (ast.Try,)
_FUNC_TYPES  = (ast.FunctionDef, ast.AsyncFunctionDef)

if hasattr(ast, "TryStar"):
    _TRY_TYPES = (*_TRY_TYPES, ast.TryStar)  # type: ignore[assignment]
if hasattr(ast, "Match"):
    _IF_TYPES = (*_IF_TYPES, ast.Match)       # type: ignore[assignment]


def _block_type(blk, entry_id: int, final_ids: set[int]) -> str:
    if blk.id == entry_id:
        return "entry"
    if blk.id in final_ids:
        return "exit"
    if not blk.statements:
        return "basic"
    last = blk.statements[-1]
    if isinstance(last, _IF_TYPES):
        return "if"
    if isinstance(last, _LOOP_TYPES):
        return "loop"
    if isinstance(last, _TRY_TYPES):
        return "try"
    if isinstance(last, _FUNC_TYPES):
        return "func_def"
    if isinstance(last, ast.ClassDef):
        return "class_def"
    return "basic"


# ── Statement serialisation ───────────────────────────────────────────────────

def _stmt_repr(node: ast.stmt, source_lines: list[str]) -> dict:
    ln = getattr(node, "lineno", None)
    if ln and 1 <= ln <= len(source_lines):
        code = source_lines[ln - 1].strip()
    else:
        try:
            code = ast.unparse(node)[:120]
        except Exception:
            code = type(node).__name__
    return {"line": ln, "code": code}


# ── CFG → dict conversion ─────────────────────────────────────────────────────

def _cfg_to_dict(
    cfg: CFG,
    source_lines: list[str],
    max_stmts: int,
) -> dict:
    entry_id = cfg.entryblock.id
    final_ids = {b.id for b in cfg.finalblocks}
    exit_id = cfg.finalblocks[0].id if cfg.finalblocks else None

    nodes = []
    for blk in sorted(cfg.own_blocks(), key=lambda b: b.id):
        btype = _block_type(blk, entry_id, final_ids)

        stmts = []
        for s in blk.statements:
            if max_stmts and len(stmts) >= max_stmts:
                break
            stmts.append(_stmt_repr(s, source_lines))

        succs = [
            {"to": lnk.target.id, "label": lnk.get_exitcase().strip()}
            for lnk in blk.exits
        ]

        nodes.append({"id": blk.id, "type": btype, "stmts": stmts, "succs": succs})

    n_edges = sum(len(n["succs"]) for n in nodes)
    has_loops = any(n["type"] == "loop" for n in nodes)
    has_try   = any(n["type"] == "try"  for n in nodes)

    return {
        "entry_id": entry_id,
        "exit_id":  exit_id,
        "stats": {
            "n_blocks": len(nodes),
            "n_edges":  n_edges,
            "has_loops": has_loops,
            "has_try":   has_try,
        },
        "nodes": nodes,
    }


# ── BFS levels ────────────────────────────────────────────────────────────────

def _bfs_levels(graph: dict) -> list[list[dict]]:
    """BFS from entry_id; skip back-edges (label == ''); returns level list."""
    by_id = {n["id"]: n for n in graph["nodes"]}
    entry_id = graph["entry_id"]
    if entry_id not in by_id:
        return []

    visited: dict[int, int] = {}
    queue: deque[tuple[int, int]] = deque([(entry_id, 0)])
    levels: dict[int, list[dict]] = {}

    # Detect back-edges heuristically: any edge to an already-visited node
    # that is at a lower depth (loop header is upstream).
    while queue:
        nid, depth = queue.popleft()
        if nid in visited:
            continue
        visited[nid] = depth
        levels.setdefault(depth, []).append(by_id[nid])
        for succ in by_id[nid]["succs"]:
            tid = succ["to"]
            if tid not in visited and tid in by_id:
                queue.append((tid, depth + 1))

    if not levels:
        return []
    return [levels.get(d, []) for d in range(max(levels) + 1)]


# ── High-level provider ───────────────────────────────────────────────────────

class CFGContextProvider:
    """
    Extracts CFG representations from Python source code using py2cfg.

    Usage::

        provider = CFGContextProvider(CFGConfig("configs/cfg_config/cfg_config.yaml"))
        cfg_json, cfg_levels_json, stats = provider.extract_cfg_from_code(source)
    """

    def __init__(self, config: CFGConfig):
        self.config = config

    def extract_cfg_from_code(self, code: str) -> tuple[str | None, str | None, dict]:
        """
        Parse *code* and return:

          cfg_json        — JSON string, full graph
          cfg_levels_json — JSON string, BFS level list
          stats           — dict with summary statistics

        On parse/build failure returns (None, None, {"error": str}).
        """
        try:
            code = textwrap.dedent(code)
            ast.parse(code)  # early syntax check with clear error
        except SyntaxError as exc:
            return None, None, {"error": f"SyntaxError: {exc}"}

        try:
            cfg = CFGBuilder().build_from_src("prog", code)
        except Exception as exc:
            return None, None, {"error": f"CFGBuilder: {exc}"}

        source_lines = code.splitlines()
        max_stmts = self.config.max_stmts_per_block

        graph = _cfg_to_dict(cfg, source_lines, max_stmts)

        if self.config.expand_functions:
            functions = {}
            for fname, fcfg in cfg.functioncfgs.items():
                key = fname
                suffix = 2
                while key in functions:
                    key = f"{fname}_{suffix}"
                    suffix += 1
                functions[key] = _cfg_to_dict(fcfg, source_lines, max_stmts)
            graph["functions"] = functions

        levels = _bfs_levels(graph)

        stats = graph["stats"].copy()
        if self.config.expand_functions:
            stats["n_functions"] = len(graph.get("functions", {}))

        return (
            json.dumps(graph, ensure_ascii=True),
            json.dumps(levels, ensure_ascii=True),
            stats,
        )
