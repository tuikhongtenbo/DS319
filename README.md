# SpatialMQA Reimplementation

Clean reimplementation of [SpatialMQA](https://github.com/liuziyan/SpatialMQA) aligned with the original training and inference behavior. This repository provides a unified dispatcher (`main.py`) over model-specific trainers and inference scripts.

## EmbSpatial experiments

Use the existing **conda env `spatial`**. The complete, resumable sequence is:

```bash
conda activate spatial
bash scripts/embspatial.sh --smoke  # isolated under outputs/embspatial_smoke
bash scripts/embspatial.sh          # full four-run experiment
```

Install missing extras with `python -m pip install -r src/requirements/requirement_embspatial.txt`.
The runner downloads the pinned original Phineas476 release, decodes images, freezes
a seed-42 image-grouped 90/10 SFT train/dev split, and removes any SFT/Bench image
overlap. Only relation QA is trained; its question variants cycle by epoch.
The full benchmark is always 3,640 questions. Dataset manifests include split
checksums and counts. Large datasets, checkpoints and outputs are git-ignored.

BLIP is fully tuned at LR 6e-7, microbatch 8 × accumulation 2. HF LLaVA-1.5-7B
uses rank-128/alpha-256 language-model LoRA plus the multimodal projector, frozen
vision encoder, LR 2e-4, two GPUs and ZeRO-2 (microbatch 1 × accumulation 8 × 2
GPUs). Both use BF16, effective batch 16, at most 30 epochs and patience 10.
The best checkpoint maximizes generated SFT QA accuracy. The actual SFT release
answers close/far questions with object names, so these are matched against a
unique object candidate from the sample's object list; the other four groups
use extracted relations. This corrects the initial plan's relation-only dev
scorer, which would reject even correct depth answers. Neither parser uses the
gold answer to interpret predictions. The relation parser rejects ambiguity and
negation but does not verify subject/object ordering. Ties retain the earlier epoch.

Both inference settings use identical MCQ prompts with all four options and
greedy generation (one beam, 20 new tokens). Only generated tokens are scored.
Bench parser `choice_semantic_v2` accepts explicit answer letters in natural
phrasing, exact or uniquely contained option text, common spatial paraphrases,
and a bare relation identifying exactly one option. Exact/longest object names
resolve nested names such as toilet/toilet paper. Full spatial sentences retain
entity order; bare relations cannot infer a depth object's identity. A rejected
alternative after a comma/semicolon or "but" ("B, not A") does not negate the
positive answer. Other negation, uncertainty, ambiguous or contradictory evidence
remains invalid. This is reproducible linguistic matching, not an unrestricted
semantic model; unseen paraphrases can still be missed. Gold answers and question
relation labels are never used to resolve Bench predictions. Parser version is
recorded in metrics; previous zero-shot results are in `parser_v1_archive/`.
P/R are macro over
A/B/C/D; F1 is the harmonic mean of those macro P/R, matching the existing
SpatialMQA convention rather than conventional mean per-class F1. Horizon groups
left/right, depth close/far, and vertical above/under, using the question's
`relation` field. Empty-axis smoke metrics are null, not zero.

Artifacts live under `outputs/embspatial/`: `status.json`, four experiment
directories with raw predictions, metrics, pinned configs/environment versions,
training logs, best weights and resume state. `summary.csv` and `summary.json`
are produced only after all four complete, aligned Bench runs pass validation;
the seven reported metric columns are percentages. Re-running the runner resumes
inference and training. To re-score: `python main.py --mode eval --dataset
embspatial --out_results outputs/embspatial/blip_zero_shot` (one shell line).
The original SpatialMQA configs remain the default. LLaVA uses the HF conversion
instead of the legacy native library; pad-to-square preprocessing is preserved.

## SpatialMQA supported models

| Task      | Model          | Setting                |
| --------- | -------------- | ---------------------- |
| Finetune  | BLIP-vqa-base  | Full                   |
| Finetune  | BLIP2-opt-2.7B | LoRA                   |
| Finetune  | LLaVA-1.5-7B   | LoRA (external script) |
| Finetune  | SpaceLLaVA     | LoRA (external script) |
| Inference | BLIP-vqa-base  | Zero-shot              |
| Inference | BLIP2-opt-2.7B | Zero-shot              |
| Inference | LLaVA-1.5-7B   | Zero-shot / LoRA       |
| Inference | SpaceLLaVA     | Zero-shot / LoRA       |
| Inference | GPT-4o         | 0-shot / 1-shot        |
| Inference | Qwen-VL        | 0-shot / 1-shot        |

## Architecture

- `src/trainers/` — model-specific training loops or external script generators
- `src/inference/` — model-specific inference logic
- `src/datasets/preprocessing.py` — shared prompts and path helpers
- `src/datasets/collator.py` — batch padding for BLIP-family trainers
- `src/metrics/metrics.py` — macro P/R/F1/Acc aligned with original eval
- `main.py` — CLI dispatcher for train / infer / eval
- `scripts/*.sh` — ready-to-run shortcuts for every model and task

## Getting Started

### 1. Installation

```bash
git clone https://github.com/tuikhongtenbo/DS319.git
cd DS319
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

For LLaVA / SpaceLLaVA, install from the upstream repo (do **not** rely on `pip install llava` alone — it pins `torch==2.1.2`, which is unavailable on Python 3.12+):

```bash
bash scripts/setup_llava.sh /workspace/LLaVA
```

### 2. Dataset Preparation

Bundled splits live in `src/datasets/data/`:

```text
src/datasets/data/
├── train.jsonl   # 3780 samples
├── dev.jsonl     # 536 samples
└── test.jsonl    # 1076 samples
```

Download COCO2017 test images:

```bash
bash scripts/download_coco.sh
```

On Windows PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/download_coco.ps1
```

Expected image layout:

```text
data/images/COCO2017/
├── 000000000933.jpg
└── ...
```

### 3. Fine-Tuning

Run fine-tuning for each model with a single command:

```bash
# BLIP (full fine-tune)
bash scripts/blip_ft.sh --out_checkpoint ./outputs/blip_checkpoints --out_results ./outputs/blip_logs

# BLIP-2 (LoRA)
bash scripts/blip2_ft.sh --out_checkpoint ./outputs/blip2_checkpoints --out_results ./outputs/blip2_logs

# LLaVA (LoRA — generates external script, run inside LLaVA repo)
bash scripts/llava_ft.sh --out_checkpoint ./outputs/llava_checkpoints --out_results ./outputs/llava_logs
# then: bash outputs/llava_checkpoints/train_llava.sh  (inside LLaVA repo)

# SpaceLLaVA (LoRA — generates external script, run inside SpaceLLaVA repo)
bash scripts/spacellava_ft.sh --out_checkpoint ./outputs/spacellava_checkpoints --out_results ./outputs/spacellava_logs
# then: bash outputs/spacellava_checkpoints/train_spacellava.sh  (inside SpaceLLaVA repo)
```

**Logs saved under `--out_results`:**

- `losses.json` — training loss per step
- `dev_loss.json` — eval loss per epoch
- `log.json` — train loss + eval loss + lr per epoch
- `last_dev_metric.json` — best eval loss at end of training

### 4. Inference

Run inference for each model with a single command:

```bash
# BLIP
bash scripts/blip_infer.sh --out_results ./outputs/blip_results

# BLIP-2
bash scripts/blip2_infer.sh --out_results ./outputs/blip2_results

# LLaVA (HuggingFace)
bash scripts/llava_infer.sh --out_results ./outputs/llava_results

# LLaVA (vLLM — fast)
bash scripts/llava_infer_vllm.sh --out_results ./outputs/llava_results

# SpaceLLaVA (HuggingFace)
bash scripts/spacellava_infer.sh --out_results ./outputs/spacellava_results

# SpaceLLaVA (vLLM — fast)
bash scripts/spacellava_infer_vllm.sh --out_results ./outputs/spacellava_results

# GPT-4o 0-shot
bash scripts/gpt_infer_0_shot.sh --api_key YOUR_OPENAI_API_KEY --out_results ./outputs/gpt_0shot

# GPT-4o 1-shot
bash scripts/gpt_infer_1_shot.sh --api_key YOUR_OPENAI_API_KEY --out_results ./outputs/gpt_1shot

# Qwen 0-shot (DashScope API, OpenAI-compatible)
QWEN_API_KEY=YOUR_DASHSCOPE_API_KEY bash scripts/qwen_infer_0_shot.sh --out_results ./outputs/qwen_0shot

# Qwen 1-shot (DashScope API, OpenAI-compatible)
QWEN_API_KEY=YOUR_DASHSCOPE_API_KEY bash scripts/qwen_infer_1_shot.sh --out_results ./outputs/qwen_1shot

# Optional: override the default model from src/configs/train_qwen.yaml
bash scripts/qwen_infer_0_shot.sh --api_key YOUR_DASHSCOPE_API_KEY --model_name qwen3.5-flash --out_results ./outputs/qwen_0shot
```

**All inference scripts** accept these common arguments:

| Argument          | Description                                                 |
| ----------------- | ----------------------------------------------------------- |
| `--jsonl_dir`   | Path to dataset directory (default:`src/datasets/data`)   |
| `--image_dir`   | Path to image directory (default:`data/images/COCO2017`)  |
| `--out_results` | Output directory for predictions                            |
| `--shots`       | Number of shots (0 or 1) — auto-set by script for GPT/Qwen |
| `--api_key`     | Optional API key override for GPT/Qwen; Qwen also reads `QWEN_API_KEY` from env or `.env` |
| `--model_name`  | Optional Qwen model override (default: `qwen3.5-flash` in `train_qwen.yaml`) |

Predictions are saved to `{out_results}/predictions.jsonl`.

### 5. Evaluation

```bash
python main.py \
    --mode eval \
    --out_results ./outputs/blip2_results
```

Metrics are printed and saved to `{out_results}/metrics.json`.

## Notes

- BLIP2 training uses manual cross-entropy with `ignore_index=1` and early stopping on dev loss, matching the original repo.
- LLaVA / SpaceLLaVA finetuning depends on upstream repositories; DS319 generates the required data files and shell scripts.
- If GPU memory is limited, pass `--batch_size 1` or `--batch_size 2` to the ft scripts.
- Large model downloads (LLaVA, ~10 GB) disable XET automatically in `main.py`. If a download fails mid-way, remove the partial cache entry and retry:

```bash
rm -rf ~/.cache/huggingface/hub/models--liuhaotian--llava-v1.5-7b
bash scripts/download_hf_model.sh liuhaotian/llava-v1.5-7b
df -h /workspace   # ensure >15 GB free
```
