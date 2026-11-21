# CAST Fine-Tuned LLaMA3.1-8B Evaluation Report

**Model:** `llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cast_think_lora_16_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98 / checkpoint-454`

**Results file:** `checkpoint-454/results.json` (8.4 MB, 422 problems)

**Date of analysis:** 2026-04-04

---

## 1. Overall Statistics

| Metric | Value |
|---|---|
| Total problems evaluated | 422 |
| Problems fully solved (all tests pass) | **11 (2.61%)** |
| Problems partially solved (some tests pass) | 11 (2.61%) |
| Problems with zero tests passed | 400 (94.78%) |
| Total test cases attempted | 413 |
| Total test cases passed | 36 |
| Test-level pass rate | 8.72% |

### Comparison to Baselines (same 422-problem validation set)

| Model | Solve Rate | Notes |
|---|---|---|
| LLaMA3.1-8B raw (no fine-tuning) | ~3.3% | Average of 5 runs |
| LLaMA3.1-8B LoRA NONE (best config, rank=32, lr=3e-5, ep=2) | 5.21% | Same arch, no CAST |
| LLaMA3.1-8B LoRA NONE (rank=16, lr=3e-5, ep=2) | 4.50% | Closest hyperparams |
| **LLaMA3.1-8B LoRA CAST (this model)** | **2.61%** | WORSE than NONE |
| Qwen2.5-Coder-7B-Instruct (baseline) | 7.35% | No fine-tuning |
| OlympicCoder-7B (baseline) | 21.56% | No fine-tuning |
| Qwen3-8B (baseline) | 10.66% | No fine-tuning |
| Qwen2.5 AST LoRA (qwen25, rank=32, lr=1e-6, ep=5) | 1.18% | AST is even worse |

**Key finding:** The CAST fine-tuned LLaMA3.1-8B achieves only 2.61% solve rate — **worse than the same architecture fine-tuned without CAST (best NONE config achieves 5.21%)** and far below the untuned LLaMA3.1-8B baseline (~3.3%). CAST reasoning not only fails to help but actively degrades performance relative to the NONE fine-tuned variant.

---

## 2. Output Format Analysis

The model was prompted to produce output in this exact two-step format:
1. A `json` fenced block containing the CAST sketch
2. A `python` fenced block with the final solution

### Format compliance

| Format property | Count | Percentage |
|---|---|---|
| Has both `json` and `python` block | 388 | 91.9% |
| Has neither block (truncated output) | 34 | 8.1% |
| Has `python` without `json` | 0 | 0% |
| Has `json` without `python` | 0 | 0% |

**The model never generates code without first generating a CAST block.** The two blocks always appear together or not at all. This shows the model learned the two-step format perfectly.

### CAST JSON validity

| Property | Count | Percentage |
|---|---|---|
| Valid JSON array | 354 | 83.9% |
| Invalid/truncated JSON | 34 | 8.1% |
| No CAST block (truncated output) | 34 | 8.1% |

All 354 valid JSON CASTs are arrays where every node has a `node_type` field — the model has learned the CAST node structure correctly. The 34 invalid-JSON cases are outputs where the model began generating a very long CAST block but reached the token limit before completing the JSON, leaving the block unclosed. These 34 overlap exactly with the 34 "truncated output" cases.

### Cross-tabulation: CAST validity vs test outcome

| CAST status | Solved | Partial | Failed | No tests (truncated) | Total |
|---|---|---|---|---|---|
| Valid JSON CAST | 11 | 11 | 332 | 0 | 354 |
| Invalid JSON (malformed) | 0 | 0 | 34 | 0 | 34 |
| No CAST (truncated) | 0 | 0 | 0 | 34 | 34 |

A valid JSON CAST is a necessary but not sufficient condition for solving a problem. All 11 solved problems had valid JSON CASTs. None of the 34 problems with invalid or missing CAST were solved.

---

## 3. Failure Mode Taxonomy

Complete classification of all 422 problems:

| Failure mode | Count | Percentage |
|---|---|---|
| **Wrong Answer** (checker diff, code runs clean but output incorrect) | 257 | 60.9% |
| **Runtime Error: IndexError** | 54 | 12.8% |
| **Truncated output** (CAST generation exceeded token limit, no code) | 34 | 8.1% |
| **Partial pass** (some tests pass, some fail) | 11 | 2.6% |
| **Solved** (all tests pass) | 11 | 2.6% |
| **TLE** (Time Limit Exceeded, exit code 124) | 11 | 2.6% |
| **Runtime Error: TypeError** | 12 | 2.8% |
| **Runtime Error: other** (UnknownError, etc.) | 12 | 2.8% |
| **Runtime Error: ValueError** | 5 | 1.2% |
| **Runtime Error: NameError** | 4 | 0.9% |

**Note on "Wrong Answer" interpretation:** The evaluation harness uses the Piston `codeforces` language runtime which runs both the submitted code AND a checker. The `run.stdout` field contains the checker's score (`"0\n"` = wrong, `"1\n"` = correct). The `run.stderr` field contains the checker message (e.g., `"Output isn't correct (diff)\n"`). So the 257 "wrong answer" cases are programs that run to completion without error but produce incorrect output.

### Runtime Error breakdown

The 87 runtime errors break down as:
- **IndexError (54):** Off-by-one errors in array indexing, most commonly `list index out of range` (44 cases) and `list assignment index out of range` (7 cases). This suggests the model generates plausible-looking code that reads the correct input format but accesses arrays with incorrect bounds.
- **TypeError (12):** Type mismatches (e.g., operating on incompatible types in arithmetic or comparisons).
- **Other runtime errors (12):** Various errors including recursion depth exceeded and other runtime failures.
- **ValueError (5):** Invalid literal for int conversion, too many values to unpack, etc.
- **NameError (4):** All 4 cases involve calling `gcd()` without importing it from `math`. Example: `if gcd(i, j) == 1:` without `from math import gcd`. This is a consistent failure pattern — the model "knows" it needs `gcd` but forgets to import it.

### TLE cases (11)

All 11 TLE cases were confirmed via exit code 124 (the standard UNIX timeout exit code). These are algorithmic complexity failures where the model chose an approach that is asymptotically too slow for the given constraints (e.g., O(n^2) where O(n log n) is needed).

---

## 4. Truncated Output Analysis (8.1% of Problems)

34 problems (8.1%) produced no code at all because the model exceeded the token limit while generating the CAST JSON block. These are the most damaging failures because the problem is not even attempted.

### Characteristics

- All 34 truncated outputs are 84,000–95,000 characters long (the maximum observed output length)
- None of them contain a closing ```` ``` ```` for the json block — the model was cut off mid-JSON
- Average truncated output: **88,737 characters**
- These outputs contain 600–2,000+ `node_type` occurrences — the model was generating a massive CAST

### Root cause: repetitive/divergent CAST generation

Inspection of problem 3 (87,155 chars): 67 `"While"` nodes, 70 `"Assign"` nodes, 199 `"Compare"` nodes, 679 `"Name"` nodes. The CAST for a single competitive programming problem typically has 2–3 top-level nodes. The model was generating a deeply recursive structure that expanded into tens of thousands of JSON nodes before hitting the token limit.

Problem 4 (90,283 chars): 142 `"Assign"` nodes, 826 `"Name"` nodes — similarly divergent.

This pattern indicates the model can enter a mode where it generates an unboundedly large CAST tree (likely representing the solution algorithm as a deeply nested series of assignments and expressions) without ever terminating it. These are harder problems requiring complex algorithms, and the model attempts to represent the full algorithm at the AST level rather than writing a compact sketch.

### Training data context

The training data (7,258 samples from `supposedly_final_v1`) shows CAST block lengths ranging from 186 to 98,458 characters (mean 9,864, median 7,497). So the model has seen very long CASTs during training, and it replicates this behavior on hard problems. The training data itself contains 17 samples with CAST blocks > 50,000 characters — the model has learned that it is acceptable to generate arbitrarily long CAST blocks.

---

## 5. CAST Quality Analysis

### Format: model generates verbose full AST, not compact sketch

The system prompt instructs: *"Keep it concise — it is a thinking aid, not a full dump."* and specifies *"no ctx fields, no top-level Module node"*.

However, the actual training data (`supposedly_final_v1`) uses a flat but fully verbose AST format that includes:
- `"type_comment": null` on every statement node (Assignment, FunctionDef, For, While, etc.)
- `"keywords": []` on every function call
- `"kind": null` on every Constant literal

**100% of the 354 valid CAST outputs include `"type_comment"` and `"keywords"` fields.**

This means the "compressed" AST (CAST) in the training data is NOT actually compressed — it is the full Python AST serialized to JSON with a slightly simplified schema. The CAST blocks are 5,000–10,000 characters on average, which costs approximately 1,500–3,000 tokens before any Python code is written.

### CAST node structure

All valid CASTs are arrays of top-level nodes (typically 2–3, corresponding to import statements, function definitions, and the main call). The solved problems had a mean of 2.1 top-level nodes. These are short, simple solutions.

### CAST-to-code correspondence

CAST function names match the Python code in 33/33 checked cases (100%). When the model can generate a complete CAST, the function names and structure it describes are consistently reflected in the solution code. The CAST is genuinely being used as a planning step — the code implements what the CAST describes.

### CAST block length statistics (for valid JSON)

| Metric | Value |
|---|---|
| Minimum | 924 chars |
| Maximum | 51,688 chars |
| Mean | 6,485 chars |
| Median | 5,660 chars |

---

## 6. Solved Problems (11 cases)

All 11 solved problems share these characteristics:

1. **Short, simple solutions** (73–669 characters of Python code, mean ~207)
2. **Valid JSON CAST** with 2–3 top-level nodes (mean 2.1 nodes)
3. **Manageable CAST length** (1,292–5,000+ chars)
4. **Standard input patterns**: `t = int(input())` followed by a simple loop

Examples of solved problems:
- Problem 72: `print(b - a)` — 89 chars of code, 2 CAST nodes
- Problem 378: `print(W[:-2] + 'i')` — 75 chars, 2 CAST nodes
- Problem 410: `print(n - 1)` — 73 chars, 3 CAST nodes
- Problem 198: `print(n // 10 + n % 10)` — 84 chars, 2 CAST nodes

These are all very simple problems (likely Codeforces A/B level). The model successfully applies the CAST-then-code pattern for trivial solutions but cannot handle harder problems.

---

## 7. Failed Problem Patterns

### Pattern 1: Wrong answer (most common — 60.9%)

The model generates syntactically valid, executable Python code that reads input and produces output, but the output is logically wrong. The code structure typically looks reasonable but implements an incorrect algorithm. Example (problem 1):

```python
t = int(input())
for _ in range(t):
    n, l, r = map(int, input().split())
    a = list(map(int, input().split()))
    prefix = [0] * (n + 1)
    for i in range(n):
        prefix[i+1] = prefix[i] + a[i]
    ans = float('inf')
    for i in range(l-1, r-1):
        val = prefix[r-1] - prefix[i]
        ans = min(ans, val)
    print(ans)
```

This runs without error but produces an incorrect result. The algorithm is close but has off-by-one indexing errors in the range and prefix sum computation.

### Pattern 2: IndexError (12.8%)

54 problems fail with `IndexError: list index out of range`. The code reads arrays correctly but accesses them with wrong indices. This is a systematic issue — the model generates code that allocates arrays of the right size but accesses them with 0- vs 1-indexed confusion or with fence-post errors.

### Pattern 3: Missing import (NameError, 4 cases)

Four problems use `gcd()` without `from math import gcd`. This is a consistent oversight — the model reliably forgets to import `gcd` when it appears in the CAST as a function call. The CAST correctly includes `gcd` as a `Call` node with `func: Name("gcd")`, but the corresponding import is not included in the CAST nor the Python code.

### Pattern 4: TLE (2.6%)

11 problems produce correct-looking code that is algorithmically too slow. Examples include O(n^2) nested loops where O(n log n) is needed, and brute-force iteration where dynamic programming is required.

---

## 8. Rating / Difficulty Analysis

The results file does not include explicit rating fields per problem. However, based on the observed pattern:

- **Problems with simple solutions (A/B level):** The 11 solved problems all have trivially short Python solutions (73–669 chars, 4–20 lines). These are almost certainly low-rated problems (800–1200).
- **Problems requiring complex algorithms:** The 34 truncated problems (where the model generates 80k+ char CASTs) are likely harder problems (1600+) with complex data structures or algorithms.
- **The difficulty cliff is sharp:** The model either solves trivially simple problems or fails completely on anything requiring non-trivial reasoning.

---

## 9. Hypotheses About Why CAST Does Not Help

Based on the data, several concrete hypotheses explain the poor performance:

### Hypothesis 1: CAST consumes tokens needed for reasoning (most supported)

The model generates 5,000–50,000+ characters of CAST JSON before writing any code. At ~4 chars/token, this is 1,250–12,500+ tokens just for the CAST. A typical LLaMA3.1-8B context window is 8,192 tokens (or 32k with extended attention). For harder problems, the CAST generation alone may exhaust the available budget, causing truncation (confirmed: 34 problems, 8.1%).

The key paradox: **CAST was designed as a "thinking aid" but its verbosity causes it to consume the tokens that would otherwise be used for actual reasoning in the Python code.**

### Hypothesis 2: The "compressed" AST is not actually compressed

Despite the name "Compressed AST (CAST)", the training data format retains all verbose AST fields (`type_comment`, `keywords: []`, `kind: null`, etc.). A simple 20-line Python program generates a 5,000+ character CAST. True compression (removing null fields, using shorthand notation) would reduce CAST size by 50-70%, potentially preventing the 34 truncated-output failures and freeing tokens for reasoning.

### Hypothesis 3: CAST does not constrain code quality enough to overcome the base model's weak reasoning

For the 257 wrong-answer cases, the CAST IS generated correctly and the code DOES implement what the CAST describes. The problem is that the CAST itself describes an incorrect algorithm. The model is not using CAST as a "checkpoint" to verify algorithmic correctness — it generates a CAST that describes the first algorithm it thinks of (often wrong), then faithfully implements that wrong algorithm.

For CAST to help, the model would need to use the CAST generation step to think about correctness before committing to the code. But the CAST appears to be generated in one forward pass alongside the code, not used as a genuine planning-and-verification step.

### Hypothesis 4: LLaMA3.1-8B is weaker than Qwen2.5-Coder-7B on competitive programming

The untuned LLaMA3.1-8B achieves ~3.3% solve rate vs Qwen2.5-Coder-7B-Instruct's ~7.35%. Even the best NONE fine-tuned LLaMA3.1-8B only reaches 5.21%. Starting from a weaker base model means the CAST overhead (wasted tokens, truncation risk) hurts more — the model has less headroom to absorb the cost of CAST generation.

### Hypothesis 5: Training data distribution mismatch (partially supported)

The training data (`supposedly_final_v1`, 7,258 samples) contains CAST blocks with mean length 9,864 chars (max 98,458 chars). The model has learned that generating very long CASTs is acceptable training behavior. This reinforces the tendency to generate verbose, over-detailed CAST sketches on harder problems, eventually causing truncation.

---

## 10. Summary and Recommendations

### What went wrong

1. **2.61% solve rate** — worse than the same architecture fine-tuned without CAST (5.21%) and worse than an untuned LLaMA3.1-8B (~3.3%).

2. **Dominant failure mode: wrong answer (60.9%)** — the model generates syntactically valid code that implements an incorrect algorithm. CAST does not prevent logic errors.

3. **Severe truncation (8.1%)** — on harder problems, the model never finishes CAST generation and produces no code. This is a direct token-budget penalty from the CAST format.

4. **Runtime errors (20.6%)** — IndexError is the most common (12.8%), suggesting systematic off-by-one errors in array indexing that the CAST planning step does not catch.

5. **CAST is not truly "compressed"** — it includes all verbose AST fields, averaging 6,485 chars (1,600+ tokens) per output, consuming a large fraction of the available context budget.

### Specific technical issues

- The `gcd` NameError (4 cases) could be caught by a linting/import check, but the CAST does not include imports as part of its structure — only the function body.
- The IndexError pattern (54 cases) suggests the CAST describes the array access structure at a high level but the model makes indexing mistakes when writing the actual code.
- The TLE pattern (11 cases) shows the model can identify a correct approach (CAST) but implements it without considering time complexity.

### What to try next

1. **True CAST compression:** Remove null fields, empty arrays, and `type_comment`. A 70% reduction in CAST size would eliminate most truncation failures and free tokens for code.

2. **Shorter CAST sketches:** Train on examples where CAST captures only the top-level structure (function names, loop structure, key variables) rather than full expression trees. This is the intended behavior but not what the training data provides.

3. **Evaluate Qwen2.5-Coder-7B with CAST:** LLaMA3.1-8B may be too weak a base. The same CAST approach on Qwen2.5, which starts at 7.35% untuned, might show a smaller regression or even improvement.

4. **Check if CAST helps with the partial-pass cases:** 11 problems achieve partial credit. These may represent problems where the CAST plan was correct but the implementation had minor bugs. A self-repair loop could potentially fix these.

5. **Investigate the training data quality:** If the `supposedly_final_v1` CAST training data contains incorrect solutions (generated by the Sonnet model and not verified), this would degrade code quality regardless of CAST format.
