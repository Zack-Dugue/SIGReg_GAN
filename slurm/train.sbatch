#!/bin/bash
#SBATCH --job-name=diag_wgan
#SBATCH --account=aalaeddini_391_0003
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

REPO_DIR="${REPO_DIR:-$HOME/SIGReg_GAN}"
DATA_DIR="${DATA_DIR:-${SCRATCH:?Set SCRATCH or DATA_DIR}/gan_data}"
OUT_DIR="${OUT_DIR:-${SCRATCH:?Set SCRATCH or OUT_DIR}/GAN_CHECKPOINTS}"

ARM="${ARM:-sigreg}"
DATASET="${DATASET:-celeba}"
SEED="${SEED:-0}"
STEPS="${STEPS:-2}"

if [[ ! -f "$REPO_DIR/train.py" ]]; then
    echo "Cannot find $REPO_DIR/train.py" >&2
    exit 2
fi

if [[ ! -f "$DATA_DIR/celeba/list_eval_partition.txt" &&
      ! -f "$DATA_DIR/list_eval_partition.txt" ]]; then
    echo "Cannot find CelebA under DATA_DIR=$DATA_DIR" >&2
    echo "Set DATA_DIR to your gan_data directory or the celeba directory itself." >&2
    exit 2
fi

mkdir -p "$OUT_DIR"
cd "$REPO_DIR"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export PYTHONUNBUFFERED=1

module load miniforge
conda activate SIGRegGAN

srun --kill-on-bad-exit=1 python "$REPO_DIR/train.py" \
    --dataset "$DATASET" \
    --data-dir "$DATA_DIR" \
    --outdir "$OUT_DIR" \
    --arm "$ARM" \
    --seed "$SEED" \
    --steps "$STEPS" \
    --devices 2 \
    --num-nodes 1 \
    --batch-size "${BATCH_PER_GPU:-64}" \
    --workers "${WORKERS_PER_GPU:-4}" \
    --optimizer "${OPTIMIZER:-muon}" \
    --generator "${GENERATOR:-resnet64}" \
    --critic "${CRITIC:-diag_affine_resnet64}" \
    --resume