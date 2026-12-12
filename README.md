# Less Effort, More Gains: Back-Briefing for Efficient Human–AI Collaboration

[![AAAI 2027 · Main Technical Track](https://img.shields.io/badge/AAAI_2027-Main_Technical_Track-2563eb)](https://xmudeeplit.github.io/post/34/)

Hongyong Zeng, Ante Wang, Yaoxiang Wang, Yujie Lin, Jingyao Liu, Hongyao Tu, Derek F. Wong, Jinsong Su, and Shuangyuan Yang

This repository provides multi-turn inference, training data generation, and fine-tuning for Back-Briefing on Medium and BigCodeBench.

[Motivation](#-motivation) · [Method](#-method) · [Quick start](#-quick-start) · [Evaluation](#-evaluation) · [Training](#-training) · [Citation](#-citation)

## 💡 Motivation

In multi-turn writing and coding tasks, users often have to read an entire response to tell whether the assistant addressed their requirements. Clarifying questions can resolve ambiguity, but they also add turns. Back-Briefing gives users a short **Task Brief** alongside the full response so they can check progress and decide when to read the details.

## 🔬 Method

In Back-Briefing, each turn produces a `full_response` and a `task_brief`. The brief describes task progress, checks the response against the user's concerns, and suggests a concrete next step. The decision-aware user simulator reads the brief first and can open the full response before deciding how to continue. [Writing prompt](backbriefing/prompts/backbriefing/system_writing.txt) · [Coding prompt](backbriefing/prompts/backbriefing/system_code.txt)

| Mode | Interaction |
| --- | --- |
| `base` | Direct answering. The simulator sees the full response. |
| `proactive` | Proactive questioning. A system prompt encourages the assistant to ask for clarification when needed. |
| `brief` | Back-Briefing. The simulator reads the Task Brief first and can inspect the full response. |

For related work on proactive clarification, see [Reasoning While Asking (PIR)](https://arxiv.org/abs/2601.22139).

## 🚀 Quick start

Run the commands from the repository root. The launchers use Bash, `curl` for evaluation health checks, and CUDA GPUs for local vLLM serving. By default, the user simulator uses GPU `1` on port `8020`, and the assistant uses GPU `0` on port `8022`. Set `USER_CUDA` and `ASSISTANT_CUDA` to select devices.

```bash
conda create -y -n backbriefing_infer python=3.10
conda activate backbriefing_infer
python -m pip install -r requirements.txt
```

### Run a one-example evaluation

Prepare the [Medium dataset](examples/single_turn_ds/medium.py) at `datasets/medium_articles`, or export `MEDIUM_DATASET_PATH` in the evaluation terminal. The loader expects a Hugging Face dataset with a `train` split and `title`, `text`, and `timestamp` fields.

1. Start the user simulator in one terminal using your local simulator checkpoint.

   ```bash
   conda activate backbriefing_infer
   USER_MODEL_PATH=/path/to/user-simulator bash scripts/start_user_simulator.sh
   ```

2. Once the simulator is ready, run Back-Briefing on one Medium test example in a second terminal. The script starts and stops the assistant server for you.

   ```bash
   conda activate backbriefing_infer
   ASSISTANT_MODEL_PATH=/path/to/assistant-checkpoint \
   TARGETS=brief DATASETS=medium MEDIUM_EVAL_SIZE=1 \
   OUTPUT_ROOT=outputs/quickstart bash scripts/run_models.sh
   ```

Open `outputs/quickstart/brief/medium/v1/eval_details.json` to inspect the conversation and its scores.

## 📊 Evaluation

| Dataset | Local dataset directory | Task quality metric |
| --- | --- | --- |
| `medium` | `datasets/medium_articles` | BLEU against the reference document |
| `bigcodebench` | `datasets/bigcodebench` with split `v0.1.2` | Pass rate against the benchmark unit tests |

For BigCodeBench, use the [v0.1.2 dataset](https://huggingface.co/datasets/bigcode/bigcodebench/tree/main/data) and install the `bigcodebench` package and its local test dependencies in the inference environment. The pass-rate metric executes generated Python locally. See the [BigCodeBench local evaluation setup](https://github.com/bigcode-project/bigcodebench/blob/main/ADVANCED_USAGE.md#-local-evaluation).

With both datasets ready and the user simulator running, compare all three modes on the same assistant checkpoint.

```bash
ASSISTANT_MODEL_PATH=/path/to/assistant-checkpoint \
TARGETS=base,proactive,brief DATASETS=medium,bigcodebench \
bash scripts/run_models.sh
```

The evaluation also records reading tokens, user-message tokens, full-response read rate, and dialogue turns. Each run writes `eval_results.json` (aggregate scores) and `eval_details.json` (per-example scores and dialogue histories) under `outputs/inference/<mode>/<dataset>/v1/`. Set `OUTPUT_ROOT` to keep runs for different checkpoints separate. The script skips runs with an existing, nonempty `eval_results.json`. Set `DRY_RUN=1` to preview the commands without starting the assistant.

## 🛠 Training

### 1. Sample multi-turn conversations

Keep the user simulator running and start a sampling assistant in another terminal. In a third terminal, run the sampler from the inference environment. The example samples Medium. The sampler uses both datasets by default.

```bash
# Sampling assistant terminal
conda activate backbriefing_infer
ASSISTANT_MODEL_PATH=/path/to/assistant-checkpoint \
  bash scripts/start_sampling_assistant.sh
```

```bash
# Data generation terminal
conda activate backbriefing_infer
DATASETS=medium bash scripts/sample_data.sh
```

The sampler scores multiple candidate responses using task quality and simulated reading effort. It writes `outputs/sampled_data/<dataset>_multiturn.json` and resumes from that file on subsequent runs.

### 2. Prepare SFT and DPO data

The rejection-sampling fine-tuning (RFT) pipeline selects high-quality responses with a low full-response read rate for supervised fine-tuning (SFT). For direct preference optimization (DPO), the converter pairs the highest- and lowest-scoring valid responses at the same turn when their scores are far enough apart.

```bash
python -m scripts.engine.filter_training_data \
  --input outputs/sampled_data/medium_multiturn.json \
  --output_dir data/training/medium \
  --dataset_name medium \
  --format both
```

This produces `sft.jsonl` and `dpo.jsonl` in `data/training/medium/`. For BigCodeBench, use `bigcodebench` in the input path, output path, and dataset argument.

### 3. Fine-tune with ms-swift

```bash
conda create -y -n backbriefing_train python=3.10
conda activate backbriefing_train
python -m pip install -r requirements.txt
python -m pip install ms-swift
```

The Llama scripts default to full fine-tuning on eight GPUs with DeepSpeed ZeRO-3 and FlashAttention. The SFT script also enables Liger Kernel. Install the corresponding training dependencies for your CUDA and PyTorch environment.

```bash
MODEL_PATH=/path/to/llama-checkpoint \
  bash scripts/train/run_llama_sft.sh

MODEL_PATH=/path/to/llama-checkpoint \
  bash scripts/train/run_llama_dpo.sh
```

Use `MODEL_PATH` to choose the starting checkpoint for each run. Override `DATASET_PATH`, `OUTPUT_DIR`, `CUDA_DEVICES`, and `NPROC_PER_NODE` to match your data and hardware. To evaluate a trained checkpoint, set `ASSISTANT_MODEL_PATH` in the evaluation command above.

## 📜 Citation

```bibtex
@inproceedings{zeng2027backbriefing,
  title     = {Less Effort, More Gains: {Back-Briefing} for Efficient Human--{AI} Collaboration},
  author    = {Zeng, Hongyong and Wang, Ante and Wang, Yaoxiang and Lin, Yujie
               and Liu, Jingyao and Tu, Hongyao and Wong, Derek F. and Su, Jinsong
               and Yang, Shuangyuan},
  booktitle = {AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
