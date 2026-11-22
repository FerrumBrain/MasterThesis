#!/usr/bin/env bash
# E1 — Masking Verification for all context modalities
# Run from repo root: bash scripts/run_e1_masking.sh
# Requires: uv, meta-llama/Meta-Llama-3.1-8B-Instruct accessible via HF_TOKEN

set -euo pipefail

MODEL="meta-llama/Meta-Llama-3.1-8B-Instruct"
SAMPLES=5
DATA="${THESIS_SHAREGPT_DIR:-data/codeforces/sharegpt}"
TRAIN="${DATA}/self_repair_merged_successful_train+ast+cast+clean_sharegpt_v3"
TRAIN_RT="${DATA}/self_repair_merged_successful_train+ast+cast+runtime+compressed+clean_sharegpt_v3"
TEST="${DATA}/self_repair_successful_test+ast+cast+clean_sharegpt_v3"

run() {
    local label="$1"
    local file="$2"
    local extra="${3:-}"
    if [ ! -f "$file" ]; then
        echo "  skip: $label — missing $file"
        echo "        (regenerate with src/data_processing/pipeline_run_all.py)"
        return 0
    fi
    echo ""
    echo "════════════════════════════════════════════════════════════════════════"
    echo "  $label"
    echo "════════════════════════════════════════════════════════════════════════"
    uv run python -m src.eval.check_masking \
        --dataset-file "$file" \
        --model-name "$MODEL" \
        --num-samples "$SAMPLES" \
        $extra
}

# ── Single-step modalities (train files) ──────────────────────────────────────
run "NONE"               "${TRAIN}_none_nothink_ascii.json"
run "AST"                "${TRAIN}_ast_think_ascii.json"
run "CAST"               "${TRAIN}_cast_think_ascii.json"
run "RUNTIME"            "${TRAIN_RT}_runtime_think_ascii.json"
run "RUNTIME_TRUNCATED"  "${TRAIN_RT}_runtime_truncated_think_ascii.json"
run "RUNTIME_SATURATED"  "${TRAIN_RT}_runtime_saturated_think_ascii.json"
run "RUNTIME_COMBINED"   "${TRAIN_RT}_runtime_combined_think_ascii.json"
run "RUNTIME_LOOPS"      "${TRAIN_RT}_runtime_loops_think_ascii.json"
run "RUNTIME_VARS"       "${TRAIN_RT}_runtime_vars_think_ascii.json"

# ── Single-step modalities (test files — CFG variants only exist in test) ─────
TEST_CFG="${DATA}/self_repair_successful_test+ast+cast+clean_sharegpt_v3"
run "CFG"                    "${TEST_CFG}_cfg_think_ascii.json"
run "CFG_STRUCT"             "${TEST_CFG}_cfg_struct_think_ascii.json"
run "CFG_STRUCT_FULL"        "${TEST_CFG}_cfg_struct_full_think_ascii.json"
run "CFG_LEVELS"             "${TEST_CFG}_cfg_levels_think_ascii.json"
run "CFG_LEVELS_STRUCT_FULL" "${TEST_CFG}_cfg_levels_struct_full_think_ascii.json"

# ── Two-step modalities (--multi-turn: both IR turn and code turn must be trained) ──
run "CFG_STRUCT_FULL (two-step)"        "${TEST_CFG}_cfg_struct_full_two_step_ascii.json"        "--multi-turn"
run "CFG_LEVELS_STRUCT_FULL (two-step)" "${TEST_CFG}_cfg_levels_struct_full_two_step_ascii.json" "--multi-turn"
run "CFG (two-step)"                    "${TEST_CFG}_cfg_two_step_ascii.json"                    "--multi-turn"
run "CFG_STRUCT (two-step)"             "${TEST_CFG}_cfg_struct_two_step_ascii.json"             "--multi-turn"
run "CFG_LEVELS (two-step)"             "${TEST_CFG}_cfg_levels_two_step_ascii.json"             "--multi-turn"

echo ""
echo "════════════════════════════════════════════════════════════════════════"
echo "  E1 complete. Review warnings above — look for:"
echo "    🔴 CRITICAL  : zero trained tokens or no masked tokens"
echo "    ⚠️  WARNING   : turn count mismatch or missing python code block"
echo "════════════════════════════════════════════════════════════════════════"
