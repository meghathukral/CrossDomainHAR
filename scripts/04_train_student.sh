#!/usr/bin/env bash
# 04_train_student.sh
#
# Stage 3: student model self-training
#   joint loss = CE(source)  +  λ_kl · KL(teacher‖student)  +  λ_sim · SimCLR(target)
#
# Hyperparameters are looked up from cfg/hyperparameters.yaml
# (student.<source>.<target>); λ_kl, λ_sim, pseudo_threshold, and aug
# are shared across all cells.
#

set -euo pipefail
cd "$(dirname "$0")/.."

SOURCE="${1:-mobiact}"
TARGET="${2:-hhar}"
FOLD="${3:-0}"
CFG="cfg/student_training.yaml"
HP="scripts/_lookup_hp.py"

TEACHER="trained_models/sup/${SOURCE}/teacher_model_best.pkl"
if [ ! -f "$TEACHER" ]; then
  echo "  ✗ teacher checkpoint missing at ${TEACHER}"; exit 1
fi

declare -A NCLASSES_BASE=(
  [mobiact]=11 [hhar]=6
)
declare -A SRC_FILE=(
  [mobiact]="data_preparation/mobiact/all_data/as_source/mobiactv2_3_sr_50.joblib"
  [hhar]="data_preparation/hhar/all_data/as_source/hhar_watch_sr_50.joblib"
)
declare -A TGT_FILE=(
  [hhar]="hhar_watch_sr_50_fold_${FOLD}.joblib"
  [mobiact]="mobiactv2_3_sr_50_fold_${FOLD}.joblib"
)
# Your own dataset: set these instead of editing the maps above.
NC_BASE="${CDH_NUM_CLASSES:-${NCLASSES_BASE[$SOURCE]:-}}"
BASE_DATA="${CDH_SOURCE_FILE:-${SRC_FILE[$SOURCE]:-}}"
TGT_DATA="${CDH_TARGET_FILE:-data_preparation/${TARGET}/all_data/${SOURCE}_scaler/${TGT_FILE[$TARGET]:-}}"
if [ -z "$NC_BASE" ] || [ -z "$BASE_DATA" ]; then
  echo "  ✗ unknown source '$SOURCE'. Add it to the maps in this script, or pass"
  echo "    CDH_NUM_CLASSES=<n> CDH_SOURCE_FILE=<path> CDH_TARGET_FILE=<path>."
  exit 1
fi
SAVE="trained_models/self_training/source_${SOURCE}_target_${TARGET}/fold_${FOLD}"

LR=$(python "$HP" student "$SOURCE" "$TARGET" learning_rate 2>/dev/null || true)
WD=$(python "$HP" student "$SOURCE" "$TARGET" weight_decay  2>/dev/null || true)
BS=$(python "$HP" student "$SOURCE" "$TARGET" batch_size    2>/dev/null || true)
if [ -z "$LR" ]; then
  echo "  note: no tuned hyperparameters for ${SOURCE} -> ${TARGET}; using the"
  echo "        defaults in ${CFG}. Tune them for your own data."
fi

TMP=$(mktemp)
SED_ARGS=(
  -e "s|^num_of_base_classes: .*|num_of_base_classes: ${NC_BASE}|"
  -e "s|^base_data_filepath: .*|base_data_filepath: \"${BASE_DATA}\"|"
  -e "s|^target_data_filepath: .*|target_data_filepath: \"${TGT_DATA}\"|"
  -e "s|^trained_teacher_models_path: .*|trained_teacher_models_path: \"${TEACHER}\"|"
  -e "s|^model_save_path: .*|model_save_path: \"${SAVE}\"|"
)
[ -n "$LR" ] && SED_ARGS+=(-e "s|^learning_rate: .*|learning_rate: ${LR}|")
[ -n "$WD" ] && SED_ARGS+=(-e "s|^weight_decay: .*|weight_decay: ${WD}|")
[ -n "$BS" ] && SED_ARGS+=(-e "s|^batch_size: .*|batch_size: ${BS}|")
sed "${SED_ARGS[@]}" "$CFG" > "$TMP"

echo "═══════════════════════════════════════════════"
echo "  Stage 3: student  ${SOURCE} → ${TARGET}  fold ${FOLD}"
echo "          lr=${LR:-cfg}  wd=${WD:-cfg}  bs=${BS:-cfg}  (λ_kl=0.7  λ_sim=0.8  τ=0.3)"
echo "═══════════════════════════════════════════════"
mkdir -p "$SAVE"
python -m cba.har.self_training --config-filepath "$TMP"
rm -f "$TMP"

echo ""
echo "Done. Student checkpoint: ${SAVE}/student_model_best.pkl"
echo ""
echo "Next step:  bash scripts/05_fewshot_eval.sh ${SOURCE} ${TARGET} ${FOLD}"
