#!/usr/bin/env bash
# 02_train_teacher.sh
#
# Stage 1: train the source teacher with supervised cross-entropy. Hyperparameters
# are looked up from cfg/hyperparameters.yaml (teacher.<source>).
#
# Usage:
#   bash scripts/02_train_teacher.sh mobiact          # default
#   bash scripts/02_train_teacher.sh hhar
#

set -euo pipefail
cd "$(dirname "$0")/.."

SOURCE="${1:-mobiact}"
CFG="cfg/teacher_training.yaml"
HP="scripts/_lookup_hp.py"

# Number of source classes per dataset (fixed by dataset definition, not tunable)
declare -A NCLASSES=(
  [mobiact]=11 [hhar]=6
)
declare -A SRCFILE=(
  [mobiact]="data_preparation/mobiact/all_data/as_source/mobiactv2_3_sr_50.joblib"
  [hhar]="data_preparation/hhar/all_data/as_source/hhar_watch_sr_50.joblib"
)

# Your own dataset: set these two env vars instead of editing the maps above.
#   CDH_NUM_CLASSES=<n> CDH_SOURCE_FILE=<path> bash scripts/02_train_teacher.sh mydata
NC="${CDH_NUM_CLASSES:-${NCLASSES[$SOURCE]:-}}"
DATA="${CDH_SOURCE_FILE:-${SRCFILE[$SOURCE]:-}}"
if [ -z "$NC" ]; then
  echo "  ✗ unknown source '$SOURCE'. Either add it to the maps in this script,"
  echo "    or pass CDH_NUM_CLASSES=<n> CDH_SOURCE_FILE=<path>."
  exit 1
fi
if [ ! -f "$DATA" ]; then echo "  ✗ source joblib not at $DATA — see the schema in the README and run scripts/00_download_data.sh"; exit 1; fi

# Tuned values if we have them for this dataset; otherwise keep whatever the
# stage template already carries, so an unknown dataset still runs.
LR=$(python "$HP" teacher "$SOURCE" learning_rate 2>/dev/null || true)
WD=$(python "$HP" teacher "$SOURCE" weight_decay  2>/dev/null || true)
BS=$(python "$HP" teacher "$SOURCE" batch_size    2>/dev/null || true)
EP=$(python "$HP" teacher "$SOURCE" num_of_epochs 2>/dev/null || true)
if [ -z "$LR" ]; then
  echo "  note: no tuned hyperparameters for source '$SOURCE'; using the"
  echo "        defaults in ${CFG}. Tune them for your own data."
fi

TMP=$(mktemp)
SED_ARGS=(
  -e "s|num_of_classes: .*|num_of_classes: ${NC}|"
  -e "s|base_data_filepath: .*|base_data_filepath: \"${DATA}\"|"
  -e "s|model_save_path: .*|model_save_path: \"trained_models/sup/${SOURCE}\"|"
)
[ -n "$LR" ] && SED_ARGS+=(-e "s|learning_rate: .*|learning_rate: ${LR}|")
[ -n "$WD" ] && SED_ARGS+=(-e "s|weight_decay: .*|weight_decay: ${WD}|")
[ -n "$BS" ] && SED_ARGS+=(-e "s|batch_size: .*|batch_size: ${BS}|")
[ -n "$EP" ] && SED_ARGS+=(-e "s|num_of_epochs: .*|num_of_epochs: ${EP}|")
sed "${SED_ARGS[@]}" "$CFG" > "$TMP"

echo "═══════════════════════════════════════════════"
echo "  Stage 1: teacher  source=${SOURCE}  C=${NC}  lr=${LR:-cfg}  wd=${WD:-cfg}  bs=${BS:-cfg}  ep=${EP:-cfg}"
echo "═══════════════════════════════════════════════"
python -m cba.har.supervised --config-filepath "$TMP"
rm -f "$TMP"
echo ""
echo "Done. Teacher checkpoint: trained_models/sup/${SOURCE}/teacher_model_best.pkl"
echo ""
echo "Next step:  bash scripts/03_pseudolabel.sh ${SOURCE} hhar 0"
