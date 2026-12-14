# Less Effort, More Gains: Back-Briefing for Efficient Human–AI Collaboration

<!-- [![AAAI 2027 · Main Technical Track](https://img.shields.io/badge/AAAI_2027-Main_Technical_Track-2563eb)](https://xmudeeplit.github.io/post/34/) -->

This repository contains the evaluation and training code for Back-Briefing, a method for reducing reading effort in multi-turn human–AI collaboration.

[Motivation](#-motivation) · [Demo](#-demo) · [Method](#-method) · [Quick start](#-quick-start) · [Evaluation](#-evaluation) · [Training](#-training) · [Acknowledgments](#-acknowledgments) · [Citation](#-citation)

## 💡 Motivation

In multi-turn writing and coding tasks, users often read an entire response just to check whether it addresses their request. Back-Briefing provides a short **Task Brief** alongside the full response.

[![Comparison of direct answering, proactive questioning, and Back-Briefing](images/interaction_paradigm.png)](images/interaction_paradigm.pdf)

## 🎮 Demo

Choose a model and one of its supported interaction modes. In the example below, you can review the Task Brief for an article about Xiamen University before selecting **View full response** to read the draft.

[![Back-Briefing chat showing the Task Brief for a 500-word article about Xiamen University](images/demo.png)](images/demo.png)

### 1. Deploy the assistant model

You can use any chat model supported by vLLM. This example uses Llama 3.1 8B Instruct on GPU 7.

```bash
CUDA_VISIBLE_DEVICES=7 vllm serve "$HOME/models/Meta-Llama-3.1-8B-Instruct" \
  --served-model-name Llama-3.1-8B-Instruct --host 127.0.0.1 --port 8022 \
  --max-model-len 16384
```

### 2. Launch the web app

In a second terminal, run the following commands from the repository root. Set `ASSISTANT_MODEL_NAME` to match `--served-model-name`.

```bash
python -m pip install -r demo/requirements.txt
DEMO_BACKEND=vllm ASSISTANT_MODEL_NAME=Llama-3.1-8B-Instruct \
  python -m uvicorn demo.app:app --host 127.0.0.1 --port 7863
```

For a model picker, start each vLLM server, edit [models.json](demo/models.json), and replace `ASSISTANT_MODEL_NAME=...` with `DEMO_MODELS_FILE=demo/models.json`. The first model is selected by default. Set `modes` to limit each model’s interaction modes and `profile` to lock it to writing or coding.

Open [the demo](http://127.0.0.1:7863/). For remote access, forward port `7863` over SSH.


## 🚀 Quick start

Run from the repository root. The local setup uses two CUDA GPUs and `curl`.

```bash
conda create -y -n backbriefing_infer python=3.10
conda activate backbriefing_infer
python -m pip install -r requirements.txt
```

To evaluate one example, place the Medium dataset in `datasets/medium_articles`. See the [Medium dataset loader](examples/single_turn_ds/medium.py) for the expected format.

Start the user simulator from a local checkpoint.

```bash
USER_MODEL_PATH=/path/to/user-simulator bash scripts/start_user_simulator.sh
```

Once it is ready, open another terminal and run Back-Briefing with a local assistant checkpoint.

```bash
conda activate backbriefing_infer
ASSISTANT_MODEL_PATH=/path/to/assistant-checkpoint \
  TARGETS=brief DATASETS=medium MEDIUM_EVAL_SIZE=1 \
  OUTPUT_ROOT=outputs/quickstart bash scripts/run_models.sh
```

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

## 🛠 Training

### 1. Sample multi-turn conversations

Keep the user simulator running and start the sampling assistant in another terminal.

```bash
conda activate backbriefing_infer
ASSISTANT_MODEL_PATH=/path/to/assistant-checkpoint bash scripts/start_sampling_assistant.sh
```

Run the sampler in a separate terminal.

```bash
conda activate backbriefing_infer
DATASETS=medium bash scripts/sample_data.sh
```

### 2. Prepare SFT and DPO data

```bash
python -m scripts.engine.filter_training_data \
  --input outputs/sampled_data/medium_multiturn.json \
  --output_dir data/training/medium \
  --dataset_name medium
```

### 3. Set up the training environment

Create a separate environment for fine-tuning with [ms-swift](https://github.com/modelscope/ms-swift).

```bash
conda create -y -n backbriefing_train python=3.10
conda activate backbriefing_train
python -m pip install -r requirements.txt
python -m pip install ms-swift tensorboard liger-kernel
python -m pip install flash-attn --no-build-isolation
```

### 4. Configure the training scripts

Adjust the settings in the [SFT script](scripts/train/run_llama_sft.sh) or [DPO script](scripts/train/run_llama_dpo.sh) to match your setup.

### 5. Launch training

Choose a training method using the data prepared in step 2.

**Supervised fine-tuning (SFT)**

```bash
DATASET_PATH=data/training/medium/sft.jsonl bash scripts/train/run_llama_sft.sh
```

**Direct preference optimization (DPO)**

```bash
DATASET_PATH=data/training/medium/dpo.jsonl bash scripts/train/run_llama_dpo.sh
```

## 🙏 Acknowledgments

We thank the teams behind the open-source projects we build on.

- [CollabLLM](https://github.com/Wuyxin/collabllm) - A framework for training language models to actively collaborate with users in multi-turn conversations
- [ms-swift](https://github.com/modelscope/ms-swift) - ModelScope's toolkit for training and deploying large language and multimodal models

## 📜 Citation

```bibtex
@misc{zeng2026effortgainsbackbriefingefficient,
  title         = {Less Effort, More Gains: {Back-Briefing} for Efficient Human-{AI} Collaboration},
  author        = {Zeng, Hongyong and Wang, Ante and Wang, Yaoxiang and Lin, Yujie
                   and Liu, Jingyao and Tu, Hongyao and Wong, Derek F. and Su, Jinsong
                   and Yang, Shuangyuan},
  year          = {2026},
  eprint        = {2612.18539},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.18539}
}
```
