#!/usr/bin/env bash
# Evaluation on DynSuperCLEVR (all 1,155 val questions) and the fixed 2,000-item ComPhy val subset.
# Evaluation environment (requirements/eval.txt).
#   bash scripts/5_eval.sh [model: local dir or Hugging Face id, default $WORK/pearl] [results dir]
set -euo pipefail
source "$(dirname "$0")/config.sh"
MODEL=${1:-$WORK/pearl}
OUT=${2:-results/eval}
CUDA_VISIBLE_DEVICES=$EVAL_GPU python tools/infer.py --model "$MODEL" --dataset DynSuperCLEVR --root "$DYN_ROOT" --out "$OUT"
CUDA_VISIBLE_DEVICES=$EVAL_GPU python tools/infer.py --model "$MODEL" --dataset ComPhy --root "$COMPHY_ROOT" --limit 2000 --out "$OUT"
python tools/score.py "$OUT"
