#!/usr/bin/env bash
# 03_pseudolabel.sh
#
# Stage 2: run the source teacher over a target dataset, keep
# high-confidence predictions as pseudo-labels.
#
# Usage:
#   bash scripts/03_pseudolabel.sh mobiact hhar 0
#   bash scripts/03_pseudolabel.sh <SOURCE> <TARGET> <FOLD>
#

set -euo pipefail
cd "$(dirname "$0")/.."

SOURCE="${1:-mobiact}"
TARGET="${2:-hhar}"
FOLD="${3:-0}"
CFG="cfg/pseudolabel_generation.yaml"

TEACHER="trained_models/sup/${SOURCE}/teacher_model_best.pkl"
if [ ! -f "$TEACHER" ]; then
  echo "  ✗ teacher checkpoint missing at ${TEACHER} — run scripts/02_train_teacher.sh ${SOURCE} first"
  exit 1
fi

declare -A NCLASSES=(
  [mobiact]=11 [hhar]=6 [motionsense]=6 [myogym]=31
  [mhealth]=13 [pamap]=12 [rwhar]=8
)
NC="${NCLASSES[$SOURCE]}"

TMP=$(mktemp)
sed \
  -e "s|^base: .*|base: ${SOURCE}|" \
  -e "s|^target: .*|target: ${TARGET}|" \
  -e "s|^fold: .*|fold: ${FOLD}|" \
  -e "s|^num_of_classes: .*|num_of_classes: ${NC}|" \
  -e "s|^trained_teacher_path: .*|trained_teacher_path: \"${TEACHER}\"|" \
  "$CFG" > "$TMP"

echo "═══════════════════════════════════════════════"
echo "  Stage 2: pseudo-labelling ${TARGET} fold ${FOLD} using ${SOURCE} teacher"
echo "═══════════════════════════════════════════════"
python -m cba.har.pseudolabel_generation --config-filepath "$TMP"
rm -f "$TMP"

echo ""
echo "Done. Pseudo-labels stored alongside the target joblib."
echo ""
echo "Next step:"
echo "  bash scripts/04_train_student.sh ${SOURCE} ${TARGET} ${FOLD}"
