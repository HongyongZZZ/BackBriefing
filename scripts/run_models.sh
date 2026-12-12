#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON_BIN="${PYTHON_BIN:-python}"
USER_API_BASE="${USER_API_BASE:-http://127.0.0.1:8020/v1}"
USER_MODEL="${USER_MODEL:-hosted_vllm/user-simulator}"

ASSISTANT_MODEL_PATH="${ASSISTANT_MODEL_PATH:-models/meta-llama/Llama-3.1-8B-Instruct}"
ASSISTANT_MODEL_NAME="${ASSISTANT_MODEL_NAME:-Llama-3.1-8B-Instruct}"
ASSISTANT_PORT="${ASSISTANT_PORT:-8022}"
ASSISTANT_CUDA="${ASSISTANT_CUDA:-0}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.95}"

TARGETS="${TARGETS:-base,proactive,brief}"
DATASETS="${DATASETS:-medium,bigcodebench}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/inference}"
REPEAT_COUNT="${REPEAT_COUNT:-1}"
MAX_TURNS="${MAX_TURNS:-14}"
MAX_WORKERS="${MAX_WORKERS:-64}"
MAX_METRIC_WORKERS="${MAX_METRIC_WORKERS:-64}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-1200}"
DRY_RUN="${DRY_RUN:-0}"

VLLM_PID=""
VLLM_LOG="${OUTPUT_ROOT}/vllm_logs/assistant.log"

print_command() {
  printf '%q ' "$@"
  printf '\n'
}

stop_vllm() {
  if [[ -z "${VLLM_PID}" ]]; then
    return
  fi
  kill "${VLLM_PID}" 2>/dev/null || true
  wait "${VLLM_PID}" 2>/dev/null || true
  VLLM_PID=""
}

trap stop_vllm EXIT INT TERM

wait_for_vllm() {
  local waited=0
  until curl -fsS "http://127.0.0.1:${ASSISTANT_PORT}/health" >/dev/null 2>&1; do
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
      tail -n 50 "${VLLM_LOG}" >&2 || true
      return 1
    fi
    if (( waited >= STARTUP_TIMEOUT )); then
      echo "Timed out waiting for assistant vLLM." >&2
      tail -n 50 "${VLLM_LOG}" >&2 || true
      return 1
    fi
    sleep 1
    waited=$((waited + 1))
  done
}

start_vllm() {
  local -a command=(
    "${PYTHON_BIN}" -m vllm.entrypoints.openai.api_server
    --model "${ASSISTANT_MODEL_PATH}"
    --served-model-name "${ASSISTANT_MODEL_NAME}"
    --host 0.0.0.0
    --port "${ASSISTANT_PORT}"
    --max_model_len 16384
    --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}"
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  )
  if [[ "${DRY_RUN}" == "1" ]]; then
    print_command env "CUDA_VISIBLE_DEVICES=${ASSISTANT_CUDA}" "${command[@]}"
    return
  fi

  mkdir -p "$(dirname "${VLLM_LOG}")"
  if curl -fsS "http://127.0.0.1:${ASSISTANT_PORT}/health" >/dev/null 2>&1; then
    echo "Assistant port ${ASSISTANT_PORT} is already in use." >&2
    return 1
  fi
  CUDA_VISIBLE_DEVICES="${ASSISTANT_CUDA}" \
    "${command[@]}" >"${VLLM_LOG}" 2>&1 &
  VLLM_PID=$!
  wait_for_vllm
}

run_eval() {
  local condition="$1"
  local dataset_name="$2"
  local eval_size
  local -a metrics

  case "${dataset_name}" in
    medium)
      eval_size="${MEDIUM_EVAL_SIZE:-269}"
      metrics=("document->bleu" read_token_amount reply_token_amount full_read_rate turns)
      ;;
    bigcodebench)
      eval_size="${BIGCODEBENCH_EVAL_SIZE:-228}"
      metrics=("code->pass_rate" read_token_amount reply_token_amount full_read_rate turns)
      ;;
    *)
      echo "Unsupported dataset: ${dataset_name}" >&2
      return 2
      ;;
  esac

  local user_kwargs
  local assistant_kwargs
  local eval_kwargs
  printf -v user_kwargs '{"model":"%s","api_base":"%s"}' \
    "${USER_MODEL}" "${USER_API_BASE}"
  printf -v assistant_kwargs \
    '{"model":"hosted_vllm/%s","temperature":0.8,"api_base":"http://127.0.0.1:%s/v1"}' \
    "${ASSISTANT_MODEL_NAME}" "${ASSISTANT_PORT}"
  printf -v eval_kwargs '{"model":"%s","api_base":"%s"}' \
    "${USER_MODEL}" "${USER_API_BASE}"

  local repeat
  for ((repeat = 1; repeat <= REPEAT_COUNT; repeat++)); do
    local output_dir="${OUTPUT_ROOT}/${condition}/${dataset_name}/v${repeat}"
    local -a command=(
      "${PYTHON_BIN}" -m scripts.engine.inference
      --condition "${condition}"
      --dataset_name "${dataset_name}"
      --output_dir "${output_dir}"
      --eval_metric_names "${metrics[@]}"
      --user_generation_kwargs "${user_kwargs}"
      --assistant_generation_kwargs "${assistant_kwargs}"
      --eval_generation_kwargs "${eval_kwargs}"
      --eval_size "${eval_size}"
      --max_turns "${MAX_TURNS}"
      --max_workers "${MAX_WORKERS}"
      --max_metric_workers "${MAX_METRIC_WORKERS}"
    )
    if [[ "${DRY_RUN}" == "1" ]]; then
      print_command "${command[@]}"
    elif [[ -s "${output_dir}/eval_results.json" ]]; then
      echo "Skipping completed run: ${output_dir}"
    else
      mkdir -p "${output_dir}"
      "${command[@]}" >"${output_dir}/inference.log" 2>&1
    fi
  done
}

[[ "${DRY_RUN}" == "0" || "${DRY_RUN}" == "1" ]] || {
  echo "DRY_RUN must be 0 or 1." >&2
  exit 2
}
[[ "${REPEAT_COUNT}" =~ ^[1-9][0-9]*$ ]] || {
  echo "REPEAT_COUNT must be a positive integer." >&2
  exit 2
}

IFS=',' read -r -a selected_targets <<< "${TARGETS}"
for target in "${selected_targets[@]}"; do
  case "${target}" in
    base|proactive|brief) ;;
    *)
      echo "Unsupported target: ${target}" >&2
      exit 2
      ;;
  esac
done
IFS=',' read -r -a selected_datasets <<< "${DATASETS}"
for dataset_name in "${selected_datasets[@]}"; do
  case "${dataset_name}" in
    medium|bigcodebench) ;;
    *)
      echo "Unsupported dataset: ${dataset_name}" >&2
      exit 2
      ;;
  esac
done

if [[ "${DRY_RUN}" != "1" ]]; then
  [[ -d "${ASSISTANT_MODEL_PATH}" ]] || {
    echo "Missing assistant model: ${ASSISTANT_MODEL_PATH}" >&2
    exit 1
  }
  curl -fsS "${USER_API_BASE%/v1}/health" >/dev/null
fi

start_vllm
for target in "${selected_targets[@]}"; do
  for dataset_name in "${selected_datasets[@]}"; do
    run_eval "${target}" "${dataset_name}"
  done
done
