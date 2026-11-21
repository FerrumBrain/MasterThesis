# Fidelity Category Distribution — Validation Subset

For each Analysis section model, the tables below show how many entries in each
fidelity category fall in the 281-problem **validation subset** vs the full 422-problem test set.

**Base rate**: 281/422 = **66.6%**. Categories with Val% below this base rate
concentrate on problems _not_ solvable by Sonnet (harder), while Val% above it
concentrate on the easier (Sonnet-solvable) problems.

## CAST two-step ep=5 (checkpoint-1135)

| Category | Total | Val | Val% | Solved | Val solved |
|----------|------:|----:|-----:|-------:|----------:|
| Exact match | 322 | 222 | 68.9% | 14 | 13 |
| Mismatch | 50 | 30 | 60.0% | 1 | 1 |
| Invalid JSON | 26 | 18 | 69.2% | 0 | 0 |
| No code block | 23 | 10 | 43.5% ← | 0 | 0 |
| Unparseable code | 1 | 1 | 100.0% ← | 0 | 0 |
| **Total** | **422** | **281** | **66.6%** | | |

## CFG_STRUCT_FULL two-step ep=2 (checkpoint-226)

| Category | Total | Val | Val% | Solved | Val solved |
|----------|------:|----:|-----:|-------:|----------:|
| Mismatch | 324 | 212 | 65.4% | 9 | 9 |
| Exact match | 51 | 44 | 86.3% ← | 7 | 7 |
| CFG truncated | 23 | 13 | 56.5% ← | 0 | 0 |
| Code truncated | 13 | 7 | 53.8% ← | 0 | 0 |
| JSON parse error | 9 | 4 | 44.4% ← | 0 | 0 |
| Provider failed | 2 | 1 | 50.0% ← | 0 | 0 |
| **Total** | **422** | **281** | **66.6%** | | |

## RUNTIME_TRUNC single-step ep=7 (checkpoint-1519)

| Category | Total | Val | Val% | Solved | Val solved |
|----------|------:|----:|-----:|-------:|----------:|
| Full match (path + output = provider) | 27 | 19 | 70.4% | 9 | 8 |
| Partial match (path correct, output differs) | 25 | 21 | 84.0% ← | 0 | 0 |
| Path mismatch (execution path diverges) | 289 | 198 | 68.5% | 10 | 10 |
| Provider timeout (120s) | 15 | 9 | 60.0% | 0 | 0 |
| Provider error | 35 | 22 | 62.9% | 0 | 0 |
| No code block | 31 | 12 | 38.7% ← | 0 | 0 |
| **Total** | **422** | **281** | **66.6%** | | |

## RUNTIME_SAT two-step ep=5 (checkpoint-1085)

| Category | Total | Val | Val% | Solved | Val solved |
|----------|------:|----:|-----:|-------:|----------:|
| Full match (path + output = provider) | 21 | 18 | 85.7% ← | 14 | 14 |
| Partial match (path correct, output differs) | 144 | 100 | 69.4% | 2 | 2 |
| Path mismatch (execution path diverges) | 166 | 111 | 66.9% | 4 | 4 |
| Provider timeout (120s) | 9 | 7 | 77.8% ← | 1 | 1 |
| Provider error | 36 | 20 | 55.6% ← | 0 | 0 |
| No code block | 46 | 25 | 54.3% ← | 0 | 0 |
| **Total** | **422** | **281** | **66.6%** | | |

## Notes

- `←` marks categories whose Val% deviates from the base rate by more than 10 pp.
- For CAST and CFG, fidelity is computed by comparing the model's IR output against the provider's IR derived from the model's own generated code.
- RUNTIME fidelity is computed by running the model's extracted code against the first example input (120s timeout) and comparing the resulting provider trace with the model's trace at execution path (`>>>` lines) and program output (`# Program Output:`) level. For RUNTIME_SAT the provider trace is compressed with `truncate_at_line_saturation(min_seen=2)` before comparison.
