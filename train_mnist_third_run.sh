#!/bin/bash
#SBATCH --job-name=mnist_v3
#SBATCH --output=runs/slurm_%j.log
#SBATCH --error=runs/slurm_%j.err
#SBATCH --time=03:00:00
#SBATCH --partition=gpusmall
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=4
#SBATCH --mem=32G
#SBATCH --account=dilis
#SBATCH --nodes=1

cd $SLURM_SUBMIT_DIR

uv sync

echo "Starting MNIST third run at $(date)"
uv run python3 train_mnist_third_run.py
echo "Finished at $(date)"
