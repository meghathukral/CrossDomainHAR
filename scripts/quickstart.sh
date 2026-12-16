#!/usr/bin/env bash
# quickstart.sh
#
# End-to-end reproduction of the headline Mobiact → HHAR result from
# Figure 2(a) of the paper, on a single fold. Runs all four stages in order.
#
# Assumes your prepared joblib files are already in place; see the schema
# in the README, and scripts/00_download_data.sh for the check.
#
# Usage:
#   bash scripts/quickstart.sh                 # default: Mobiact → HHAR fold 0
#   bash scripts/quickstart.sh mobiact hhar 3     # a different fold
#

set -euo pipefail
cd "$(dirname "$0")/.."

SOURCE="${1:-mobiact}"
TARGET="${2:-hhar}"
FOLD="${3:-0}"

echo "╔═══════════════════════════════════════════════════════════════╗"
echo "║  Cross-Domain HAR end-to-end run                              ║"
echo "║  Source = ${SOURCE}    Target = ${TARGET}    Fold = ${FOLD}    "
echo "╚═══════════════════════════════════════════════════════════════╝"

bash scripts/02_train_teacher.sh "${SOURCE}"
bash scripts/03_pseudolabel.sh   "${SOURCE}" "${TARGET}" "${FOLD}"
bash scripts/04_train_student.sh "${SOURCE}" "${TARGET}" "${FOLD}"
bash scripts/05_fewshot_eval.sh  "${SOURCE}" "${TARGET}" "${FOLD}"

echo ""
echo "All four stages complete."
echo "Final metrics:  logs/fewshot/source_${SOURCE}_target_${TARGET}/fold_${FOLD}/metrics.joblib"
