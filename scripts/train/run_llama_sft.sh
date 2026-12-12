#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-models/meta-llama/Llama-3.1-8B-Instruct}"
DATASET_PATH="${DATASET_PATH:-data/training/medium/sft.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/checkpoints/llama/sft/medium}"
CUDA_DEVICES="${CUDA_DEVICES:-0,1,2,3,4,5,6,7}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"

NPROC_PER_NODE="${NPROC_PER_NODE}" \
CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" \
swift sft \
    --model "${MODEL_PATH}" \
    --tuner_type full \
    --model_type llama \
    --template llama3 \
    --dataset "${DATASET_PATH}" \
    --torch_dtype bfloat16 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 4 \
    --learning_rate 2e-6 \
    --gradient_accumulation_steps 4 \
    --save_strategy epoch \
    --save_only_model true \
    --eval_steps 50 \
    --logging_steps 5 \
    --max_length 8192 \
    --output_dir "${OUTPUT_DIR}" \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 8 \
    --deepspeed zero3 \
    --use_liger_kernel true \
    --attn_impl flash_attn \
    --load_from_cache_file false \
    --report_to tensorboard
