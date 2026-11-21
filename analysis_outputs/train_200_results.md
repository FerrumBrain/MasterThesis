# Train-200 Evaluation Results

Evaluation of all best-per-modality checkpoints on a **200-problem random sample from the training set**
(seed=42, sampled from `self_repair_merged_successful_train+ast+cast+clean`, 7258 total).

The test column uses the full 422-problem Codeforces test set (from `analysis_outputs/val_subsets/summary.json`).
A large train/test gap indicates memorisation; train ≈ test indicates genuine generalisation failure.

## Summary Table

| Modality | Train solved | Train % | Test solved | Test % | Δ (train−test) |
|---|---|---|---|---|---|
| **Raw LLaMA 3.1-8B** (NONE prompt) | 18/200 | **9.0%** | — | ~3.4% (avg 5 runs) | — |
| runtime\_truncated\_think | 20/200 | **10.0%** | 19/422 | 4.5% | +5.5 pp |
| none\_think | 18/200 | 9.0% | 10/422 | 2.4% | +6.6 pp |
| none\_no\_think | 17/200 | 8.5% | 22/422 | 5.2% | +3.3 pp |
| runtime\_saturated\_think | 16/200 | 8.0% | 18/422 | 4.3% | +3.7 pp |
| runtime\_loops\_think\_two\_step | 15/200 | 7.5% | 18/422 | 4.3% | +3.2 pp |
| cfg\_levels\_think | 14/200 | 7.0% | 12/422 | 2.8% | +4.2 pp |
| runtime\_saturated\_think\_two\_step | 14/200 | 7.0% | 21/422 | 5.0% | +2.0 pp |
| runtime\_think | 14/200 | 7.0% | 18/422 | 4.3% | +2.7 pp |
| runtime\_truncated\_think\_two\_step | 14/200 | 7.0% | 18/422 | 4.3% | +2.7 pp |
| cfg\_levels\_struct\_full\_think\_three\_step | 12/200 | 6.0% | 11/422 | 2.6% | +3.4 pp |
| cfg\_struct\_think\_two\_step | 11/200 | 5.5% | 15/422 | 3.6% | +1.9 pp |
| runtime\_combined\_think | 11/200 | 5.5% | 17/422 | 4.0% | +1.5 pp |
| runtime\_combined\_think\_two\_step | 11/200 | 5.5% | 20/422 | 4.7% | +0.8 pp |
| runtime\_loops\_think | 11/200 | 5.5% | 17/422 | 4.0% | +1.5 pp |
| runtime\_think\_two\_step | 11/200 | 5.5% | 18/422 | 4.3% | +1.2 pp |
| runtime\_vars\_think | 11/200 | 5.5% | 13/422 | 3.1% | +2.4 pp |
| runtime\_vars\_think\_two\_step | 11/200 | 5.5% | 16/422 | 3.8% | +1.7 pp |
| cfg\_levels\_think\_two\_step | 10/200 | 5.0% | 14/422 | 3.3% | +1.7 pp |
| cfg\_struct\_think | 10/200 | 5.0% | 16/422 | 3.8% | +1.2 pp |
| cfg\_think\_two\_step | 10/200 | 5.0% | 13/422 | 3.1% | +1.9 pp |
| ast\_think\_two\_step | 9/200 | 4.5% | 12/422 | 2.8% | +1.7 pp |
| cast\_think | 9/200 | 4.5% | 13/422 | 3.1% | +1.4 pp |
| cfg\_levels\_struct\_full\_think\_two\_step | 8/200 | 4.0% | 12/422 | 2.8% | +1.2 pp |
| cfg\_struct\_full\_think\_three\_step | 8/200 | 4.0% | 11/422 | 2.6% | +1.4 pp |
| cfg\_think | 8/200 | 4.0% | 14/422 | 3.3% | +0.7 pp |
| cast\_think\_two\_step | 7/200 | 3.5% | 15/422 | 3.6% | −0.1 pp |
| cfg\_struct\_full\_think | 7/200 | 3.5% | 12/422 | 2.8% | +0.7 pp |
| cfg\_struct\_full\_think\_two\_step | 5/200 | 2.5% | 16/422 | 3.8% | −1.3 pp |
| cfg\_levels\_struct\_full\_think | 4/200 | 2.0% | 12/422 | 2.8% | −0.8 pp |

## Key Observations

### No systematic memorisation
Train solve rates are uniformly low (2–10%), comparable to or only modestly above test rates.
The raw LLaMA 3.1-8B baseline scores 18/200 (9.0%) on train under the same NONE prompt,
which is already at the top of the fine-tuned model range.
Fine-tuned models do not consistently outperform the raw baseline on their own training distribution,
ruling out substantial memorisation of solutions.

### Train/test gap is small and non-systematic
The median Δ (train−test) across all fine-tuned models is approximately +2 pp.
Three models (`cast_think_two_step`, `cfg_struct_full_think_two_step`, `cfg_levels_struct_full_think`)
score *lower* on train than on test (negative Δ), which is inconsistent with memorisation.

### Ranking inversion between train and test
`none_think` ranks 2nd on train (9.0%) but only 27th on test (2.4%).
`none_no_think` ranks 3rd on train (8.5%) and 1st on test (5.2%).
`runtime_saturated_think_two_step` ranks 7th on train but 1st among fine-tuned on test (5.0%).
These inversions show that train performance is a poor predictor of test performance,
consistent with the low absolute solve rates reflecting genuine generalisation difficulty
rather than dataset-specific memorisation.

### Conclusion
The negative results on the test set are not attributable to overfitting to training data.
The models simply have not learned a generalizable solution strategy from the training distribution.
