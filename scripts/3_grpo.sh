#!/usr/bin/env bash
# Stage 2: GRPO with the PEARL rewards (pearl/reward.py), starting from the merged SFT model, which is also the
# frozen KL reference and the text-only faithfulness verifier. 2,012 frontier prompts, 1,000 steps (one step = one
# prompt group of 16 completions), checkpoint every 100 steps; the release uses checkpoint-900.
# Training environment (requirements/train.txt). The release: 2x A100 80GB (policy + verifier), 12 h 49 min.
#   bash scripts/3_grpo.sh
set -euo pipefail
source "$(dirname "$0")/config.sh"
SFT=$WORK/sft/merged
OUT=$WORK/grpo
mkdir -p "$OUT"

# faithfulness verifier: the frozen SFT model, text only, served with vLLM
CUDA_VISIBLE_DEVICES=$VERIFIER_GPU vllm serve "$SFT" --served-model-name verifier --port 8010 --max-model-len 4096 \
  --gpu-memory-utilization 0.6 --dtype bfloat16 --limit-mm-per-prompt '{"image":0,"video":0}' > "$OUT/verifier.log" 2>&1 &
VPID=$!
trap 'kill $VPID 2>/dev/null' EXIT
for _ in $(seq 1 90); do curl -sf http://127.0.0.1:8010/health >/dev/null && break; sleep 10; done
curl -sf http://127.0.0.1:8010/health >/dev/null || { echo "verifier did not start, see $OUT/verifier.log"; exit 1; }
export PEARL_VERIFIER_URL=http://127.0.0.1:8010 PEARL_VERIFIER_MODEL=verifier

CUDA_VISIBLE_DEVICES=$GRPO_GPU PYTHONPATH="$PWD" \
swift rlhf \
  --rlhf_type grpo --model "$SFT" --model_type qwen3_vl \
  --external_plugins pearl/reward.py --reward_funcs pearl_format pearl_acc pearl_state pearl_faith \
  --dataset "$WORK/datasets/rl_frontier.jsonl" \
  --tuner_type lora --lora_rank 64 --lora_alpha 128 --target_modules all-linear \
  --torch_dtype bfloat16 --gradient_checkpointing true \
  --use_vllm true --vllm_mode colocate --vllm_gpu_memory_utilization 0.36 --vllm_max_model_len 8192 \
  --sleep_level 2 --offload_model false --offload_optimizer false \
  --num_generations 16 --generation_batch_size 32 --temperature 1.0 --max_completion_length 1024 --max_length 8192 \
  --per_device_train_batch_size 2 --gradient_accumulation_steps 8 \
  --loss_type grpo --importance_sampling_level token --epsilon 0.2 --epsilon_high 0.28 --beta 0.05 \
  --scale_rewards group --dynamic_sample true --max_resample_times 3 --overlong_filter false \
  --learning_rate 2e-5 --lr_scheduler_type cosine --warmup_ratio 0.02 --weight_decay 0.1 --adam_beta2 0.95 \
  --num_train_epochs 1 --max_steps 1000 --save_strategy steps --save_steps 100 --save_total_limit 30 \
  --logging_steps 5 --log_completions true --dataloader_num_workers 2 --seed 42 \
  --output_dir "$OUT" --report_to tensorboard 2>&1 | tee -a "$OUT/train.log"
