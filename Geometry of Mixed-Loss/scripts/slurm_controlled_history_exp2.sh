#!/bin/bash
#SBATCH --job-name=celnet-exp2
#SBATCH --output=logs/celnet_exp2_%A_%a.out
#SBATCH --error=logs/celnet_exp2_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --account=dept_dms
#SBATCH --qos=high_dept_dms
#SBATCH --gres=gpu:a100_20g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=20:00:00
#SBATCH --array=0-2
set -euo pipefail
SEEDS=(42 43 44)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
source /apps/easybuild/software/Anaconda3/2023.09-0/etc/profile.d/conda.sh
set +u
conda activate /project/ikoutis/an57/conda_envs/torch-cuda
set -u
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python "Geometry of Mixed-Loss/experiments/controlled_history_exp2.py" --run_seed "$SEED" --out "Geometry of Mixed-Loss/results/controlled_history_exp2/seed$SEED"
