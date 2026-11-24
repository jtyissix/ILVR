# [ACL'26 Oral] ILVR: Interleaved Latent Visual Reasoning with Selective Perceptual Modeling

**SFT v2:** See [新版一、二阶段训练指南](docs/sft_v2_zh.md) for full-history interaction without the separate question-image branch, per-subtask epoch frequencies, SFT2 CPU optimizer offload, and direct reuse of prepared data. Edit `configs/sft_v2/sft1.json` / `sft2.json`, then run `python -m sft_v2.sft1.run` / `python -m sft_v2.sft2.run`.

**SFT-III latent relaxation:** See [第三阶段训练指南](docs/sft3_relaxation_zh.md) for backbone-only text CE with autoregressive 4/3/16 latent blocks and optional distance-weighted anti-collapse loss. Set `stage2_path`, `prepared_dir`, `collapse_targets` (`0`, `1`, `12`, `123`, `23`, etc.) and `collapse_weight` in `configs/sft3/relaxation.json`, then run `python run_sft3.py`.

**SFT-II continuation from warm-up:** See [第二阶段训练指南](docs/sft2_training_zh.md) for the single stream of 4 action latents, 3 helper-conditioned interaction tokens and 16 visual latents with supervised latent start/end boundaries, four training losses, offline teacher targets, and complete checkpoint resume. Set the stage-I export and data paths in `configs/sft2/latent.json`, then run `python run_sft2.py`.

**Zebra-CoT evaluation:** See [Jigsaw / Visual Search 数据准备与评测](docs/zebra_evaluation_zh.md) for individual Parquet shards or full downloads, shared baseline/Interaction evaluation, rule scoring, and optional offline judge scoring.

**Interaction-CE continuation (new):** See [中文训练与数据准备指南](docs/interaction_training_zh.md) for frozen online reference, round-trip fusion, DeepSpeed ZeRO-2/3, checkpoint resume, inference export, and the three controlled CoMT experiments. Start with `bash run_interaction_training.sh configs/interaction/interaction_ce.json` after preparing the data and checkpoint.

**EMMA evaluation:** See [EMMA 数据准备与评测指南](docs/emma_evaluation_zh.md) for official mini/full test data, multi-image prompts, distributed response generation, and official fast or local Qwen2.5-VL-72B scoring.

[![arXiv](https://img.shields.io/badge/arXiv-2512.05665-b31b1b.svg)](https://arxiv.org/abs/2512.05665)
[![ACL 2026](https://img.shields.io/badge/ACL%202026-Accepted-success)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

**Authors:** Shuai Dong, Siyuan Wang, Xingyu Liu, Chenglin Li, Haowen Hou, Zhongyu Wei

**Affiliations:** China University of Geosciences, Wuhan; Shanghai Innovation Institute; University of Southern California; Fudan University; Zhejiang University; Shanghai Jiao Tong University.

**Venue:** ACL 2026 (**Oral Presentation**).

---

## 📖 Abstract

<!-- Please ensure you have created an 'assets' folder and uploaded 'framework.png' -->
![Model Architecture](assets/framework.png)

> **Abstract:** Interleaved reasoning paradigms enhance Multimodal Large Language Models (MLLMs) with visual feedback but are hindered by the prohibitive computational cost of re-encoding pixel-dense images. A promising alternative, latent visual reasoning, circumvents this bottleneck yet faces limitations: methods either fail to capture intermediate state evolution due to single-step, non-interleaved structures, or sacrifice precise perceptual modeling by over-compressing features. We introduce Interleaved Latent Visual Reasoning (ILVR), a framework that unifies dynamic state evolution with precise perceptual modeling. ILVR interleaves textual generation with latent visual representations that act as specific, evolving cues for subsequent reasoning. Specifically, we employ a self-supervision strategy where a momentum teacher model selectively distills relevant features from ground-truth intermediate images into sparse supervision targets. This adaptive selection mechanism guides the model to autonomously generate context-aware visual signals. Extensive experiments on multimodal reasoning benchmarks demonstrate that ILVR outperforms existing approaches, effectively bridging the gap between fine-grained perception and sequential multimodal reasoning.

---

## 📢 News
* **[2026-05-29]** 🎉 **ILVR** has been selected for an **Oral Presentation** at ACL 2026.
* **[2026-04-08]** 🎉 **ILVR** has been accepted to **ACL 2026**.
* **[2026-01-20]** 🚀 We have released the evaluation scripts (`eval.sh` and `eval.py`) and uploaded the model checkpoints to our Hugging Face repository: [shuai22/comt_ckpt](https://huggingface.co/shuai22/comt_ckpt).
* **[2025-12-08]** The code is released.
* **[2025-12-08]** The paper is released on [arXiv](https://arxiv.org/abs/2512.05665).

---

## 🛠️ Installation

### 1. Environment Setup
The code is tested with **Python 3.11**. We recommend using Conda for environment management.

```bash
# 1. Create a conda environment
conda create -n ilvr python=3.11
conda activate ilvr

# 2. Install standard dependencies
pip install -r requirements.txt

# 3. Install custom Transformers library
# ILVR requires modifications to the standard transformers library.
# We provide the modified source code in this repository.
cd transformers
pip install -e .
cd ..
```

### 2. Accelerate Configuration
This project uses HuggingFace `accelerate` for distributed training. Please configure it before running the training script.

```bash
accelerate config
```

### 3. Benchmark Evaluation

The evaluation scripts are in [`eval/`](eval/README.md). From the ILVR project root,
reuse the existing `ilvr` environment and install only the additional dependencies:

```bash
python -m pip install -r requirements-eval.txt
# Edit the globals at the top of each script before running.
python eval/download.py
python eval/evaluate.py
```

Keep the existing Torch and custom Transformers installations. The incremental
requirements use ANTLR 4.11.1 for MM-Math; the legacy EMMA fast scorer in
`requirements-emma.txt` requires 4.7.2 and needs a separate scoring environment
if it is still used. See [`eval/README.md`](eval/README.md) for configuration and results.

---

## 📚 Data Preparation

We utilize the CoMT dataset (Chain of Multi-modal Thought) as an example for constructing training data. For more details about the benchmark, please refer to the [CoMT paper](https://arxiv.org/abs/2412.12932).

### Download Data
We provide the processed data on HuggingFace. Please download it from [shuai22/comt](https://huggingface.co/datasets/shuai22/comt) and organize the directory as follows.

1. Download `TRAIN.jsonl`, `TEST.jsonl`, and `comt.tar.gz`.
2. Extract the images from the tarball.

**Expected Directory Structure:**
```text
ILVR/
├── data/
│   ├── TRAIN.jsonl
│   ├── TEST.jsonl
│   └── images_comt/      <-- Extracted from comt.tar.gz
│       ├── creation/
│       └── ...
├── src/
├── transformers/
├── run_training.sh
└── README.md
```

### Data Format
The dataset follows the JSONL format:
- **text_input**: The question/instruction.
- **image_input**: Initial input images.
- **sequence_plan**: The interleaved chain-of-thought rationale containing "text" and "helper_image" paths.

---

## 🚀 Training

We provide a shell script `run_training.sh` to launch distributed training.

### 1. Configure Script
Open `run_training.sh` and modify the paths to match your local setup:

```bash
# In run_training.sh:

# Path to the directory containing TRAIN.jsonl
DATA_PATH="/path/to/your/data" 

# Directory to save model checkpoints
SAVE_MODEL_PATH="/path/to/save/checkpoints"

# File path for training logs
LOG_FILE="/path/to/save/train.log"

# (Optional) HuggingFace Cache Directory
export HF_HOME="/path/to/cache" 
```

### 2. Run Training
Start training with the following command:

```bash
bash run_training.sh
```

**Default Hyperparameters:**
- Base Model: `Qwen/Qwen2.5-VL-7B-Instruct`
- Epochs: 15
- Gradient Accumulation Steps: 8
- Latent Size: 8

---

## 📝 Citation

If you find this project or the ILVR framework useful, please cite our paper:

```bibtex
@article{dong2025interleaved,
  title={Interleaved latent visual reasoning with selective perceptual modeling},
  author={Dong, Shuai and Wang, Siyuan and Liu, Xingyu and Li, Chenglin and Hou, Haowen and Wei, Zhongyu},
  journal={arXiv preprint arXiv:2512.05665},
  year={2025}
}
```

## 🙏 Acknowledgements
This codebase is built upon [Qwen-VL](https://github.com/QwenLM/Qwen-VL) 、 [Transformers](https://github.com/huggingface/transformers) and [Mirage](https://github.com/UMass-Embodied-AGI/Mirage). We thank the authors for their open-source contributions.

## 📄 License
This project is licensed under the [MIT License](https://opensource.org/licenses/MIT).

