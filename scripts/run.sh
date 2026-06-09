#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONDA_EXE="${CONDA_EXE:-/mnt/d/anaconda/Scripts/conda.exe}"
ENV_NAME="${ENV_NAME:-rapids-24}"
DATA_ROOT="${DATA_ROOT:-archive/chest_xray}"
OUT_DIR="${OUT_DIR:-outputs/baseline}"
EPOCHS="${EPOCHS:-12}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-2}"
IMAGE_SIZE="${IMAGE_SIZE:-224}"
DEFAULT_PROTOCOL_DIR="protocols/patient_v1"

if [[ "$DATA_ROOT" == "archive/chest_xray" && -f "$DEFAULT_PROTOCOL_DIR/manifest_train.csv" ]]; then
  DATA_ROOT="$DEFAULT_PROTOCOL_DIR"
  echo "[Info] Auto-switched data root to protocol: $DATA_ROOT"
fi

if [[ ! -f "$CONDA_EXE" ]]; then
  echo "[Error] conda.exe not found: $CONDA_EXE"
  echo "Set CONDA_EXE explicitly, e.g. CONDA_EXE=/mnt/d/anaconda/Scripts/conda.exe"
  exit 1
fi

mkdir -p "$OUT_DIR"

echo "[Run] env=$ENV_NAME data_root=$DATA_ROOT out_dir=$OUT_DIR"
"$CONDA_EXE" run -n "$ENV_NAME" python scripts/train.py \
  --data-root "$DATA_ROOT" \
  --output-dir "$OUT_DIR" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --num-workers "$NUM_WORKERS" \
  --image-size "$IMAGE_SIZE" \
  "$@"

EXPORT_DIR="$OUT_DIR/export"
mkdir -p "$EXPORT_DIR"

for f in loss_curve.png acc_curve.png confusion_matrix.png roc_curve.png summary.json history.json classification_report.json; do
  if [[ -f "$OUT_DIR/$f" ]]; then
    cp "$OUT_DIR/$f" "$EXPORT_DIR/$f"
  fi
done

echo "[Done] Exported artifacts to: $EXPORT_DIR"
ls -1 "$EXPORT_DIR" | sed 's/^/  - /'
