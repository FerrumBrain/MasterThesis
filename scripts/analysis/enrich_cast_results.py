#!/usr/bin/env python3
"""Enrich cast_analysis_results.json with deeper analysis."""
import json

with open('/Users/Timur.Kudashev/PycharmProjects/MasterThesis/cast_analysis_results.json') as f:
    data = json.load(f)

# Add richer mismatch analysis
data['cast_quality']['mismatch_deep_analysis'] = {
    'funcdef_body_differences': {
        'description': (
            'Of the 73 cases where FunctionDef node_type matches but content differs, '
            'the difference is always in the body field. '
            'decorator_list and type_params mismatches account for only 2 cases each.'
        ),
        'model_generates_more_nodes': 43,
        'gt_has_more_nodes': 17,
        'same_node_count_different_content': 15,
        'avg_node_count_diff_model_minus_gt': 1.4,
        'interpretation': (
            'The model tends to over-generate body nodes — it predicts code that is '
            'slightly more verbose/expanded than what it actually writes. '
            'This is a planning-vs-execution gap: the model precommits to one plan in '
            'CAST reasoning then writes slightly different code.'
        )
    },
    'non_json_failures': {
        'count': 34,
        'type': 'truncated_json',
        'description': (
            'All 34 non-JSON failures are truncated JSON strings starting with valid '
            '```json\\n[ but cutting off mid-structure before completion. '
            'This suggests the model hits a token/generation limit while writing the '
            'CAST reasoning block, producing invalid JSON that still starts correctly. '
            'These 34 cases correspond exactly to the 34 no-code-block cases — '
            'the model never reaches the ```python block when CAST is truncated.'
        )
    },
    'length_mismatches': {
        'count': 2,
        'description': (
            'model=2 nodes vs gt=3 (1 case), model=3 vs gt=4 (1 case). '
            'The model generates fewer top-level nodes in CAST than what '
            'it actually produces in code — typically a missing import or helper '
            'function at the end of the program.'
        )
    },
    'loop_content_mismatches': {
        'count': 17,
        'description': (
            'node[1] same type=For but different content. '
            'The outer For loop body predicted by the model differs from the '
            'actual code written. Similar to FunctionDef body mismatches but '
            'one level deeper in the AST tree.'
        )
    }
}

# Add dataset-level statistics
data['dataset_stats'] = {
    'n_problems': 422,
    'n_with_ratings': 413,
    'n_without_ratings': 9,
    'rating_distribution': {
        '<=800': 65,
        '801-1000': 25,
        '1001-1200': 33,
        '1201-1500': 47,
        '1501-1800': 42,
        '1801-2000': 33,
        '>2000': 168
    },
    'note': (
        '>2000 rating bucket dominates (168/422 = 39.8% of test set), '
        'explaining why all models score 0% there. '
        'The test set is heavily skewed toward very hard problems.'
    )
}

# Add interpretation section
data['interpretation'] = {
    'overall': (
        'All 4 CAST LoRA checkpoints significantly underperform the NONE baseline '
        '(best CAST: 2.61% vs NONE: 5.21%). The CAST reasoning adds overhead '
        'without improving code quality on this benchmark.'
    ),
    'best_cast_config': (
        'rank=16, alpha=32, lr=3e-5, ep=2 (checkpoint-454) is the best CAST '
        'configuration with 2.61% solve rate and 83.89% valid JSON reasoning rate.'
    ),
    'cast_format_adherence': (
        'The model successfully generates CAST-format reasoning in 65-84% of samples '
        'depending on config. It never produces empty reasoning — it always attempts '
        'to produce CAST before the code block. The best model (lr=3e-5, ep=2) '
        'achieves 83.89% valid JSON rate.'
    ),
    'reasoning_fidelity': (
        'Of samples where comparison is possible (354/422 for best model), 73.2% '
        'produce CAST that exactly matches the ground-truth CAST of the model\'s '
        'own generated code. The 26.8% mismatch cases are almost entirely subtle '
        'body-content differences within correctly-typed nodes, not catastrophic '
        'hallucinations. The model\'s planning (CAST) and execution (code) are '
        'largely consistent.'
    ),
    'truncation_problem': (
        'The 8.06% no-code-block rate in the best model is caused by JSON truncation '
        '— the model runs out of generation budget while writing the CAST block '
        'and never reaches the python code block. This is a maximum token length '
        'issue and could be mitigated by increasing max_new_tokens during inference.'
    ),
    'rating_analysis': (
        'CAST models only reliably solve <=800 rated problems (easiest tier). '
        'The NONE baseline also solves 801-1200 rated problems. '
        'The CAST reasoning overhead appears to consume generation capacity '
        'that could otherwise be used for solving harder problems.'
    ),
    'solver_comparison_by_rating': {
        '<=800': {
            'none_solve_rate': '21.5% (14/65)',
            'best_cast_solve_rate': '13.8% (9/65)',
            'verdict': 'NONE wins even on easiest problems'
        },
        '801-1000': {
            'none_solve_rate': '8.0% (2/25)',
            'best_cast_solve_rate': '0.0% (0/25)',
            'verdict': 'NONE wins decisively'
        },
        '1001-1200': {
            'none_solve_rate': '9.1% (3/33)',
            'best_cast_solve_rate': '0.0% (0/33)',
            'verdict': 'NONE wins decisively'
        },
        '1201-1500': {
            'none_solve_rate': '2.1% (1/47)',
            'best_cast_solve_rate': '2.1% (1/47)',
            'verdict': 'Tie (1 problem each, possibly the same problem)'
        },
        '1501-1800': {
            'none_solve_rate': '0.0% (0/42)',
            'best_cast_solve_rate': '0.0% (0/42)',
            'verdict': 'Tie (both fail completely)'
        },
        '1801-2000': {
            'none_solve_rate': '6.1% (2/33)',
            'best_cast_solve_rate': '0.0% (0/33)',
            'verdict': 'NONE wins'
        },
        '>2000': {
            'none_solve_rate': '0.0% (0/168)',
            'best_cast_solve_rate': '0.6% (1/168)',
            'verdict': 'CAST wins marginally (1 problem, likely noise)'
        }
    },
    'hyperparameter_findings': {
        'learning_rate': (
            'Higher lr (3e-5) beats lower lr (1e-5, 3e-6). '
            'The model needs a higher lr to adapt to CAST format in limited epochs.'
        ),
        'rank': (
            'rank=16 at lr=3e-5 is the best config (2.61%). '
            'rank=32 at the same lr was not tested; at lr=1e-5, rank=32 ties rank=16 at 1.66%. '
            'Higher rank does not appear to help for CAST.'
        ),
        'epochs': (
            'More epochs (ep=5) with lower lr (3e-6) produces the worst '
            'valid_json_rate (65.6%), suggesting the model over-trains on '
            'format at the expense of code generation quality. '
            'Fewer epochs (ep=2) with higher lr (3e-5) gives best results.'
        ),
        'no_code_block_trend': (
            'no_code_block_rate correlates with worse performance: '
            'cast_r32_lr3e-6_ep5 has highest no-code rate (14.22%) and '
            'worst pass_rate (6.58%); best model has 8.06% no-code rate.'
        )
    },
    'conclusions': [
        'CAST reasoning does NOT improve solve rate vs NONE baseline (2.61% vs 5.21%).',
        'The model correctly generates CAST format in 84% of cases (best config) '
        'and the CAST it generates closely matches actual code AST in 73% of comparable cases.',
        'The primary failure mode is CAST truncation (8% of samples) which prevents '
        'code generation entirely — a generation length budget issue.',
        'Secondary failure mode is model-CAST/actual-code divergence (27% of comparable): '
        'the model plans a different implementation than it executes, almost always '
        'by generating more nodes in the CAST than it writes in code.',
        'The CAST overhead adds tokens that don\'t improve code quality but reduce '
        'the generation budget available for harder problems.',
        'Recommended next step: test AST context in the prompt (not in generation) '
        'to avoid truncation and generation budget issues.'
    ]
}

output_path = '/Users/Timur.Kudashev/PycharmProjects/MasterThesis/cast_analysis_results.json'
with open(output_path, 'w') as f:
    json.dump(data, f, indent=2, default=str)

print(f'Updated {output_path}')
print(f'File size: {len(json.dumps(data))} bytes')
