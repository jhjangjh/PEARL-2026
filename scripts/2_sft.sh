#!/usr/bin/env bash
# Stage 1: state-grounded SFT from MLLM-4D-RFT-1.0 (LoRA r64/a128, 1 epoch = 489 steps), merged into $WORK/sft/merged.
# Training environment (requirements/train.txt). The release: 2x A100 80GB, 1 h 40 min, loss 0.655 -> 0.051.
#   bash scripts/2_sft.sh
set -euo pipefail
source "$(dirname "$0")/config.sh"
OUT=$WORK/sft
mkdir -p "$OUT"
NPROC_PER_NODE=$(awk -F, '{print NF}' <<< "$SFT_GPUS") CUDA_VISIBLE_DEVICES=$SFT_GPUS \
swift sft \
  --model "$BASE_MODEL" --model_type qwen3_vl \
  --tuner_type lora --lora_rank 64 --lora_alpha 128 --target_modules all-linear \
  --torch_dtype bfloat16 --gradient_checkpointing true \
  --dataset "$WORK/datasets/sft.jsonl" --max_length 6144 \
  --num_train_epochs 1 --learning_rate 1e-4 --warmup_ratio 0.05 --weight_decay 0.1 --adam_beta2 0.95 \
  --per_device_train_batch_size 1 --gradient_accumulation_steps 8 \
  --save_strategy steps --save_steps 100 --save_total_limit 2 --logging_steps 5 \
  --dataloader_num_workers 2 --seed 42 --output_dir "$OUT" --report_to tensorboard 2>&1 | tee -a "$OUT/train.log"
CK=$(ls -d "$OUT"/v*/checkpoint-* | sort -V | tail -1)
CUDA_VISIBLE_DEVICES=${SFT_GPUS%%,*} swift export --adapters "$CK" --merge_lora true --output_dir "$OUT/merged"
echo "SFT model -> $OUT/merged"
