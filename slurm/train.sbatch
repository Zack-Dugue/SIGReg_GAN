#!/bin/bash
#SBATCH --job-name=diag_wgan
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail

# Activate a Python environment with requirements installed BEFORE submission;
# Slurm exports it by default. Override these with sbatch --export=ALL,VAR=value.
: "${DATA_DIR:?Set DATA_DIR to an extracted Tiny ImageNet or CelebA parent directory}"
: "${OUT_DIR:?Set OUT_DIR to persistent checkpoint storage}"
ARM="${ARM:-sigreg}"
DATASET="${DATASET:-tiny_imagenet}"
STEPS="${STEPS:-20000}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export PYTHONUNBUFFERED=1
# One Slurm task per GPU; Lightning detects Slurm ranks and initializes DDP.
srun --kill-on-bad-exit=1 python train.py \
  --dataset "$DATASET" --data-dir "$DATA_DIR" --outdir "$OUT_DIR" \
  --arm "$ARM" --seed "${SEED:-0}" --steps "$STEPS" \
  --devices 8 --num-nodes 1 --batch-size "${BATCH_PER_GPU:-32}" \
  --workers "${WORKERS_PER_GPU:-8}" --optimizer "${OPTIMIZER:-muon}" \
  --generator "${GENERATOR:-resnet64}" --critic "${CRITIC:-diag_affine_resnet64}" \
  --resume
