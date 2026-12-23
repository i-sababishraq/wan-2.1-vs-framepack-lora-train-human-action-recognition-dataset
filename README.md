# WAN 2.1: LoRA fine-tuning, generation, and evaluation pipeline

This repository fine-tunes a LoRA adapter on the Wan 2.1 text-to-video model (T2V 1.3B) for Human Activity Recognition (HAR) activities, generates videos with the base and LoRA models, and measures how their outputs differ (LPIPS, frame-level FID, approximate FVD). It also compares two image-to-video models, Wan 2.1 I2V 14B and FramePack, against reference videos using FVD.

It is built on the official [Wan 2.1](https://github.com/Wan-Video/Wan2.1) code. A copy of the upstream project is in [`WAN2.1_upstream/`](WAN2.1_upstream/).

## Pipeline

```
Download model and dataset      scripts/download_model.py, scripts/download_kaggle_dataset.py
            |
            v
Preprocess into clips           scripts/preprocess.py        -> data/processed_full/train.jsonl
            |
            v
Train LoRA                      training/train_lora.py       -> checkpoints/lora_full/
            |
            v
Generate base and LoRA videos   scripts/eval_compare.py      -> generated_videos/full/
            |
            v
Compute metrics and plots       scripts/compute_metrics.py, scripts/plot_report.py
```

## Setup

Run all commands from the repository root. A CUDA GPU is needed for training and generation.

```bash
conda create -n wan21 python=3.10 -y
conda activate wan21

# choose the PyTorch index that matches your CUDA version
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# metrics, plots, and dataset download
pip install lpips "torchmetrics[image]" imageio imageio-ffmpeg matplotlib kaggle

export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
```

### Download the model and dataset

```bash
# Wan-AI/Wan2.1-T2V-1.3B-Diffusers -> models/Wan2.1-T2V-1.3B-Local
python scripts/download_model.py

# Kaggle: sharjeelmazhar/human-activity-recognition-video-dataset -> data/raw
python scripts/download_kaggle_dataset.py
```

The dataset script needs Kaggle credentials, either in `~/.kaggle/kaggle.json` or in the `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables.

## Usage

The SLURM scripts in [`jobs/`](jobs/) contain the account, partition, and paths of the cluster they were written for. Edit these before submitting.

### 1. Preprocess

```bash
python scripts/preprocess.py \
  --input_dir "data/raw/Human Activity Recognition - Video Dataset" \
  --output_dir data/processed_full
```

SLURM: `sbatch jobs/preprocess_full.slurm`

### 2. Train the LoRA adapter

```bash
sbatch jobs/train_lora_full.slurm
```

This trains on two GPUs with Accelerate for up to 10,000 steps. The final checkpoint is saved as `checkpoints/lora_full/lora_final_step{N}.pt`; use its actual step number in the commands below. The hyperparameters are set near the top of the script.

### 3. Generate videos

To generate LoRA videos for one activity:

```bash
python scripts/generate_videos.py \
  --lora_checkpoint checkpoints/lora_full/lora_final_step10000.pt \
  --activities "Walking While Reading Book" \
  --num_per_activity 10 \
  --num_inference_steps 100 \
  --output_dir generated_videos/lora_only
```

Leave out `--activities` to generate all seven: Clapping, Meet and Split, Sitting, Standing Still, Walking, Walking While Reading Book, and Walking While Using Phone. Leave out `--lora_checkpoint` to use the base model.

To generate matched base and LoRA videos for the comparison, with the same prompts and seeds:

```bash
python scripts/eval_compare.py \
  --lora_checkpoint checkpoints/lora_full/lora_final_step10000.pt \
  --output_dir generated_videos/full
```

SLURM: `sbatch jobs/generate_and_eval.slurm`

### 4. Compute metrics and plots

```bash
python scripts/compute_metrics.py \
  --input generated_videos/full/evaluation_results.json \
  --out generated_videos/full/evaluation_metrics_postproc_20frames.json \
  --frames_per_video 20

python scripts/plot_report.py \
  --metrics generated_videos/full/evaluation_metrics_postproc_20frames.json \
  --per_video generated_videos/full/per_video_lpips.json \
  --out generated_videos/full/report
```

These metrics compare LoRA videos with base-model videos, not with real footage. They show how much fine-tuning changed the output, not which model is better.

### Image-to-video comparison: Wan 2.1 and FramePack

Both models start from the same first frames, and `scripts/benchmark_fvd.py` scores each against the reference videos. See [`README_FRAMEWORK.md`](README_FRAMEWORK.md) for the steps.

## Results in this repository

| Path | Contents |
|---|---|
| [`generated_videos/full/`](generated_videos/full/) | Base and LoRA videos, 10 of each per activity |
| [`generated_videos/full/evaluation_metrics_all_20frames.json`](generated_videos/full/evaluation_metrics_all_20frames.json) | LoRA versus base metrics for each activity |
| [`generated_videos/full/report_merged/`](generated_videos/full/report_merged/) | Metric charts and example frames |
| [`generated_videos/i2v_wan14b_480p/`](generated_videos/i2v_wan14b_480p/), [`generated_videos/i2v_framepack_480p/`](generated_videos/i2v_framepack_480p/) | Image-to-video outputs, 70 per model |
| [`fvd_results/`](fvd_results/) | FVD scores for Wan 2.1 I2V and FramePack |

Model weights, checkpoints, and the dataset are not included.

## License

Apache 2.0, see [`LICENSE.txt`](LICENSE.txt).
