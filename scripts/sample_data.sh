#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON_BIN="${PYTHON_BIN:-python}"
USER_API_BASE="${USER_API_BASE:-http://127.0.0.1:8020/v1}"
ASSISTANT_API_BASE="${ASSISTANT_API_BASE:-http://127.0.0.1:8022/v1}"
USER_MODEL="${USER_MODEL:-hosted_vllm/user-simulator}"
ASSISTANT_MODEL="${ASSISTANT_MODEL:-hosted_vllm/Llama-3.1-8B-Instruct}"
DATASETS="${DATASETS:-medium,bigcodebench}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/sampled_data}"
NUM_CANDIDATES="${NUM_CANDIDATES:-3}"
NUM_SAMPLES="${NUM_SAMPLES:-3}"
MAX_TURNS="${MAX_TURNS:-14}"
MAX_GEN_WORKERS="${MAX_GEN_WORKERS:-8}"
MAX_WORKERS="${MAX_WORKERS:-8}"
MAX_METRIC_WORKERS="${MAX_METRIC_WORKERS:-8}"
DRY_RUN="${DRY_RUN:-0}"

print_command() {
  printf '%q ' "$@"
  printf '\n'
}

IFS=',' read -r -a selected_datasets <<< "${DATASETS}"
for dataset_name in "${selected_datasets[@]}"; do
  case "${dataset_name}" in
    medium)
      train_size="${MEDIUM_TRAIN_SIZE:-3000}"
      metrics=("document->bleu" read_token_amount full_read_rate)
      weights=(1 -0.3 -0.7)
      ;;
    bigcodebench)
      train_size="${BIGCODEBENCH_TRAIN_SIZE:-900}"
      metrics=("code->pass_rate" read_token_amount full_read_rate)
      weights=(1 -0.3 -0.7)
      ;;
    *)
      echo "Unsupported dataset: ${dataset_name}" >&2
      exit 1
      ;;
  esac

  user_kwargs="$(printf '{"model":"%s","api_base":"%s","temperature":0.9}' \
    "${USER_MODEL}" "${USER_API_BASE}")"
  assistant_kwargs="$(printf '{"model":"%s","api_base":"%s","temperature":0.8}' \
    "${ASSISTANT_MODEL}" "${ASSISTANT_API_BASE}")"
  reward_kwargs="$(printf '{"model":"%s","api_base":"%s"}' \
    "${USER_MODEL}" "${USER_API_BASE}")"

  command=(
    "${PYTHON_BIN}" -m scripts.engine.build_dataset
    --dataset_name "${dataset_name}"
    --metric_names "${metrics[@]}"
    --metric_weights "${weights[@]}"
    --user_generation_kwargs "${user_kwargs}"
    --assistant_generation_kwargs "${assistant_kwargs}"
    --reward_generation_kwargs "${reward_kwargs}"
    --output_dir "${OUTPUT_ROOT}"
    --train_size "${train_size}"
    --num_candidate_responses "${NUM_CANDIDATES}"
    --max_total_turns "${MAX_TURNS}"
    --max_new_turns 3
    --num_samples "${NUM_SAMPLES}"
    --max_gen_workers "${MAX_GEN_WORKERS}"
    --max_workers "${MAX_WORKERS}"
    --max_metric_workers "${MAX_METRIC_WORKERS}"
    --add_system_prompt_ratio 1
    --resume
  )

  if [[ "${DRY_RUN}" == "1" ]]; then
    print_command "${command[@]}"
  else
    "${command[@]}"
  fi
done
