#!/usr/bin/env bash
# 00_download_data.sh
#
# Lists the joblib files the training stages expect, and checks which of them
# are present.
#
# See the README for the full schema. In short, each file is a joblib dump of
#   {"train"/"val"/"test": {"data": (T,3) float, "labels": (T,) int}, "fold": int}
# holding one continuous, un-windowed 50 Hz tri-axial accelerometer stream.
# The code segments it for you: 50-sample windows, step 25, each window taking
# the label of its last timestep.
#
# Usage:
#   bash scripts/00_download_data.sh                # mobiact -> hhar
#   bash scripts/00_download_data.sh hhar mobiact

set -uo pipefail
cd "$(dirname "$0")/.."

SOURCE="${1:-mobiact}"
TARGET="${2:-hhar}"

declare -A SRC_FILE=(
  [mobiact]="data_preparation/mobiact/all_data/as_source/mobiactv2_3_sr_50.joblib"
  [hhar]="data_preparation/hhar/all_data/as_source/hhar_watch_sr_50.joblib"
)
declare -A TGT_STEM=(
  [hhar]="hhar_watch_sr_50"
  [mobiact]="mobiactv2_3_sr_50"
)

cat <<'EOF'

Cross-Domain HAR  -  input check
================================

Datasets:

  Mobiact v2   https://bmi.hmu.gr/the-mobifall-and-mobiact-datasets-2/
  HHAR         https://archive.ics.uci.edu/dataset/344/heterogeneity+activity+recognition

The schema for these files is in the README. Two properties it cannot express,
which the method depends on:
  * train / val / test must be user-disjoint, and the five folds rotate which
    participants are held out;
  * the target must be normalised with the SOURCE's fitted StandardScaler, not
    one fitted on the target, so the teacher sees target windows on the input
    scale it was trained on.

EOF

missing=0

src="${SRC_FILE[$SOURCE]:-}"
if [ -z "$src" ]; then echo "  unknown source '$SOURCE' (known: mobiact, hhar)"; exit 1; fi
if [ -f "$src" ]; then echo "  [ok]      $src"; else echo "  [missing] $src"; missing=1; fi

stem="${TGT_STEM[$TARGET]:-}"
if [ -z "$stem" ]; then echo "  unknown target '$TARGET' (known: mobiact, hhar)"; exit 1; fi
for f in 0 1 2 3 4; do
  t="data_preparation/${TARGET}/all_data/${SOURCE}_scaler/${stem}_fold_${f}.joblib"
  if [ -f "$t" ]; then echo "  [ok]      $t"; else echo "  [missing] $t"; missing=1; fi
done

echo ""
if [ "$missing" = "0" ]; then
  echo "All inputs present. Next:  bash scripts/quickstart.sh ${SOURCE} ${TARGET} 0"
else
  echo "Some inputs are missing - see the schema section of the README."
fi
