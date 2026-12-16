#!/usr/bin/env bash
# 05_fewshot_eval.sh
#
# Stage 4: freeze the student encoder and fine-tune a fresh MLP head on K
# labelled windows per target activity. Reports test macro-F1 averaged over
# the seeds listed in cfg/few_shot_finetuning.yaml. Hyperparameters
# (lr, wd) are looked up from cfg/hyperparameters.yaml (few_shot.<src>.<tgt>).
#

set -euo pipefail
cd "$(dirname "$0")/.."

SOURCE="${1:-mobiact}"
TARGET="${2:-hhar}"
FOLD="${3:-0}"
CFG="cfg/few_shot_finetuning.yaml"
HP="scripts/_lookup_hp.py"

STUDENT="trained_models/self_training/source_${SOURCE}_target_${TARGET}/fold_${FOLD}/student_model_best.pkl"
if [ ! -f "$STUDENT" ]; then
  echo "  ✗ student checkpoint missing at ${STUDENT}"; exit 1
fi

declare -A NC_TGT=(
  [hhar]=6 [mobiact]=11
)
declare -A TGT_FILE=(
  [hhar]="hhar_watch_sr_50_fold_${FOLD}.joblib"
  [mobiact]="mobiactv2_3_sr_50_fold_${FOLD}.joblib"
)
# Your own dataset: set these instead of editing the maps above.
NC="${CDH_NUM_CLASSES_TARGET:-${NC_TGT[$TARGET]:-}}"
TGT_DATA="${CDH_TARGET_FILE:-data_preparation/${TARGET}/all_data/${SOURCE}_scaler/${TGT_FILE[$TARGET]:-}}"
if [ -z "$NC" ]; then
  echo "  ✗ unknown target '$TARGET'. Add it to the maps in this script, or pass"
  echo "    CDH_NUM_CLASSES_TARGET=<n> CDH_TARGET_FILE=<path>."
  exit 1
fi
WORKDIR="logs/fewshot/source_${SOURCE}_target_${TARGET}/fold_${FOLD}"

LR=$(python "$HP" few_shot "$SOURCE" "$TARGET" learning_rate 2>/dev/null || true)
WD=$(python "$HP" few_shot "$SOURCE" "$TARGET" weight_decay  2>/dev/null || true)
if [ -z "$LR" ]; then
  echo "  note: no tuned hyperparameters for ${SOURCE} -> ${TARGET}; using the"
  echo "        defaults in ${CFG}. Tune them for your own data."
fi

TMP=$(mktemp)
SED_ARGS=(
  -e "s|^num_of_classes: .*|num_of_classes: ${NC}|"
  -e "s|^embedding_load_path: .*|embedding_load_path: \"${STUDENT}\"|"
  -e "s|^target_data_filepath: .*|target_data_filepath: \"${TGT_DATA}\"|"
  -e "s|^working_dir: .*|working_dir: \"${WORKDIR}\"|"
)
[ -n "$LR" ] && SED_ARGS+=(-e "s|^learning_rate: .*|learning_rate: ${LR}|")
[ -n "$WD" ] && SED_ARGS+=(-e "s|^weight_decay: .*|weight_decay: ${WD}|")
sed "${SED_ARGS[@]}" "$CFG" > "$TMP"

echo "═══════════════════════════════════════════════"
echo "  Stage 4: few-shot eval  ${SOURCE} → ${TARGET}  fold ${FOLD}"
echo "          lr=${LR:-cfg}  wd=${WD:-cfg}  K∈{2,5,10,50,100}  seeds∈{42,10,20,30,40}"
echo "═══════════════════════════════════════════════"
mkdir -p "$WORKDIR"
python -m cba.har.few_shot_finetuning --config-filepath "$TMP"
rm -f "$TMP"

echo ""
echo "Done. Per-K macro-F1 metrics: ${WORKDIR}/metrics.joblib"
