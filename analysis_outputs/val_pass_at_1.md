# Validation Set Pass@1 Results

The **validation set** consists of 281 problems from the 422-problem Codeforces test set for which Claude Sonnet has at least one correct solution.

Best checkpoint per modality (LLaMA 3.1-8B fine-tuned) is selected by highest solve count on the full 422-problem test set.

| Modality | Test solved | Test pass@1 | Val solved | Val pass@1 |
|----------|------------|-------------|-----------|------------|
| **Raw baseline** | | | | |
| raw_llama31-8b (avg 5 runs) | 14.4/422 | 3.41% | 14.4/281 | 5.12% |
| raw_llama31-8b run 1 | 15/422 | 3.55% | 15/281 | 5.34% |
| raw_llama31-8b run 2 | 15/422 | 3.55% | 15/281 | 5.34% |
| raw_llama31-8b run 3 | 14/422 | 3.32% | 14/281 | 4.98% |
| raw_llama31-8b run 4 | 14/422 | 3.32% | 14/281 | 4.98% |
| raw_llama31-8b run 5 | 14/422 | 3.32% | 14/281 | 4.98% |
| **NONE baselines** | | | | |
| none_no_think | 22/422 | 5.21% | 21/281 | 7.47% |
| none_think | 10/422 | 2.37% | 10/281 | 3.56% |
| **Free (RUNTIME)** | | | | |
| free_think | 19/422 | 4.50% | 19/281 | 6.76% |
| **RUNTIME** | | | | |
| runtime_truncated_think | 19/422 | 4.50% | 18/281 | 6.41% |
| runtime_truncated_think_two_step | 18/422 | 4.27% | 17/281 | 6.05% |
| runtime_think | 18/422 | 4.27% | 18/281 | 6.41% |
| runtime_think_two_step | 18/422 | 4.27% | 18/281 | 6.41% |
| runtime_saturated_think | 18/422 | 4.27% | 17/281 | 6.05% |
| runtime_saturated_think_two_step | 21/422 | 4.98% | 21/281 | 7.47% |
| runtime_combined_think | 17/422 | 4.03% | 17/281 | 6.05% |
| runtime_combined_think_two_step | 20/422 | 4.74% | 20/281 | 7.12% |
| runtime_loops_think | 17/422 | 4.03% | 16/281 | 5.69% |
| runtime_loops_think_two_step | 18/422 | 4.27% | 17/281 | 6.05% |
| runtime_vars_think | 13/422 | 3.08% | 13/281 | 4.63% |
| runtime_vars_think_two_step | 16/422 | 3.79% | 16/281 | 5.69% |
| **CAST / AST** | | | | |
| cast_think | 13/422 | 3.08% | 13/281 | 4.63% |
| cast_think_two_step | 15/422 | 3.55% | 14/281 | 4.98% |
| ast_think | 17/422 | 4.03% | 17/281 | 6.05% |
| ast_think_two_step | 12/422 | 2.84% | 12/281 | 4.27% |
| **CFG** | | | | |
| cfg_think | 14/422 | 3.32% | 14/281 | 4.98% |
| cfg_think_two_step | 13/422 | 3.08% | 13/281 | 4.63% |
| cfg_struct_think | 16/422 | 3.79% | 16/281 | 5.69% |
| cfg_struct_think_two_step | 15/422 | 3.55% | 15/281 | 5.34% |
| cfg_struct_full_think | 12/422 | 2.84% | 12/281 | 4.27% |
| cfg_struct_full_think_two_step | 16/422 | 3.79% | 16/281 | 5.69% |
| cfg_struct_full_think_three_step | 11/422 | 2.61% | 11/281 | 3.91% |
| cfg_levels_think | 12/422 | 2.84% | 12/281 | 4.27% |
| cfg_levels_think_two_step | 14/422 | 3.32% | 14/281 | 4.98% |
| cfg_levels_struct_full_think | 12/422 | 2.84% | 12/281 | 4.27% |
| cfg_levels_struct_full_think_two_step | 12/422 | 2.84% | 12/281 | 4.27% |
| cfg_levels_struct_full_think_three_step | 11/422 | 2.61% | 11/281 | 3.91% |

## Notes

- Val pass@1 denominators are all 281 (all val problems found in each model's test results).
- Higher val pass@1 than test pass@1 would indicate the model performs better on problems where Sonnet also succeeds (i.e., the easier/more tractable subset).
- Raw LLaMA 3.1-8B: all 5 runs have val_solved = test_solved (every problem the raw model solves is also solvable by Sonnet), so its val pass@1 = test pass@1 × (422/281).
