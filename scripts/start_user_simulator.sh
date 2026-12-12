#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
USER_MODEL_PATH="${USER_MODEL_PATH:?Set USER_MODEL_PATH to the user-simulator model directory}"
USER_MODEL_NAME="${USER_MODEL_NAME:-user-simulator}"
USER_CUDA="${USER_CUDA:-1}"
USER_PORT="${USER_PORT:-8020}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"

CUDA_VISIBLE_DEVICES="${USER_CUDA}" "${PYTHON_BIN}" \
  -m vllm.entrypoints.openai.api_server \
  --model "${USER_MODEL_PATH}" \
  --served-model-name "${USER_MODEL_NAME}" \
  --host 0.0.0.0 \
  --port "${USER_PORT}" \
  --max_model_len 16384 \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}"
