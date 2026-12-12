#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
ASSISTANT_MODEL_PATH="${ASSISTANT_MODEL_PATH:-models/meta-llama/Llama-3.1-8B-Instruct}"
ASSISTANT_MODEL_NAME="${ASSISTANT_MODEL_NAME:-Llama-3.1-8B-Instruct}"
ASSISTANT_CUDA="${ASSISTANT_CUDA:-0}"
ASSISTANT_PORT="${ASSISTANT_PORT:-8022}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"

CUDA_VISIBLE_DEVICES="${ASSISTANT_CUDA}" "${PYTHON_BIN}" \
  -m vllm.entrypoints.openai.api_server \
  --model "${ASSISTANT_MODEL_PATH}" \
  --served-model-name "${ASSISTANT_MODEL_NAME}" \
  --host 0.0.0.0 \
  --port "${ASSISTANT_PORT}" \
  --max_model_len 16384 \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
  --gpu-memory-utilization 0.95
