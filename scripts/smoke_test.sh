#!/usr/bin/env bash
# smoke_test.sh - End-to-end smoke test for the BERT→Qwen NER pipeline.
#
# Runs the full pipeline (Phase 2 + BERT + Qwen train + Qwen eval) on a small
# slice of the rich_desc data to verify nothing is broken after code changes.
#
# Usage:
#   bash scripts/smoke_test.sh               # BERT label strategy (full path)
#   bash scripts/smoke_test.sh --freq        # frequency strategy (faster, no BERT train)
#   TRAIN_N=1000 TEST_N=200 bash scripts/smoke_test.sh  # override sample counts
#
# Outputs land in: output/runs/smoke_bert_YYYYMMDD_HHMM/
#                  output/runs/smoke_freq_YYYYMMDD_HHMM/

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SRC="${PROJECT_ROOT}/src"

TRAIN_FILE="${PROJECT_ROOT}/data/train/train_final_85_rich_desc.jsonl"
TEST_FILE="${PROJECT_ROOT}/data/test/test_final_15_rich_desc.jsonl"

# Default sample sizes - override via env vars
TRAIN_N="${TRAIN_N:-500}"
TEST_N="${TEST_N:-100}"
EPOCHS="${EPOCHS:-1}"

# ── Strategy selection ────────────────────────────────────────────────────────
STRATEGY="bert"
if [[ "${1:-}" == "--freq" ]]; then
    STRATEGY="frequency"
fi

STAMP="$(date +%Y%m%d_%H%M)"
RUN_ID="smoke_${STRATEGY}_${STAMP}"

echo ""
echo "════════════════════════════════════════════════════════"
echo " SMOKE TEST  -  BERT→Qwen NER pipeline"
echo "════════════════════════════════════════════════════════"
echo " Strategy   : ${STRATEGY}"
echo " Train file : ${TRAIN_FILE}"
echo " Test file  : ${TEST_FILE}"
echo " Train N    : ${TRAIN_N}"
echo " Test N     : ${TEST_N}"
echo " Epochs     : ${EPOCHS}"
echo " Run ID     : ${RUN_ID}"
echo "════════════════════════════════════════════════════════"
echo ""

# ── Sanity checks ─────────────────────────────────────────────────────────────
if [[ ! -f "${TRAIN_FILE}" ]]; then
    echo "[ERROR] Train file not found: ${TRAIN_FILE}" >&2
    exit 1
fi
if [[ ! -f "${TEST_FILE}" ]]; then
    echo "[ERROR] Test file not found: ${TEST_FILE}" >&2
    exit 1
fi

# ── Run ───────────────────────────────────────────────────────────────────────
python "${SRC}/run_pipeline.py" \
    --qwen-only \
    --run-id        "${RUN_ID}" \
    --train-file    "${TRAIN_FILE}" \
    --test-file     "${TEST_FILE}" \
    --label-strategy "${STRATEGY}" \
    --open-labels \
    --qwen-max-samples      "${TRAIN_N}" \
    --qwen-eval-max-samples "${TEST_N}" \
    --qwen-epochs           "${EPOCHS}"

# ── Result check ──────────────────────────────────────────────────────────────
RESULT_JSON="${PROJECT_ROOT}/output/runs/${RUN_ID}/phase_qwen_results.json"
RESULT_CSV="${PROJECT_ROOT}/output/runs/${RUN_ID}/phase_qwen_results.csv"

echo ""
if [[ -f "${RESULT_JSON}" ]]; then
    echo "✓ Results JSON : ${RESULT_JSON}"
    # Print overall F1 if python + jq available
    python3 -c "
import json, sys
with open('${RESULT_JSON}') as f:
    r = json.load(f)
# find overall metrics at threshold 0.0
for block in r.get('results', []):
    if block.get('threshold') == 0.0:
        m = block.get('metrics', {}).get('overall', {})
        print(f\"  Overall F1 : {m.get('f1', 0):.4f}  P={m.get('precision',0):.4f}  R={m.get('recall',0):.4f}\")
        break
" 2>/dev/null || true
else
    echo "[WARN] Results JSON not found - pipeline may have failed." >&2
fi

[[ -f "${RESULT_CSV}" ]] && echo "✓ Results CSV  : ${RESULT_CSV}"
echo ""
echo "Smoke test complete. Run ID: ${RUN_ID}"
