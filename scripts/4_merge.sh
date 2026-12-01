#!/usr/bin/env bash
# Merge a GRPO checkpoint (default: 900, the released model) into a full model at $WORK/pearl.
#   bash scripts/4_merge.sh [step]
set -euo pipefail
source "$(dirname "$0")/config.sh"
STEP=${1:-900}
CK=$(ls -d "$WORK"/grpo/v*/checkpoint-"$STEP" | tail -1)
CUDA_VISIBLE_DEVICES=$GRPO_GPU swift export --adapters "$CK" --merge_lora true --output_dir "$WORK/pearl"
echo "PEARL model -> $WORK/pearl"
