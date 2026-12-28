#!/bin/bash
#SBATCH --job-name=celnet-1d
#SBATCH --output=logs/celnet_1d_%A_%a.out
#SBATCH --error=logs/celnet_1d_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --account=dept_dms
#SBATCH --qos=high_dept_dms
#SBATCH --gres=gpu:a100_20g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=20:00:00
#SBATCH --array=0-8
set -euo pipefail
POLICIES=(AccDiff MWM_AccDiff CE_only)
SEEDS=(42 43 44)
POLICY=${POLICIES[$((SLURM_ARRAY_TASK_ID / 3))]}
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 3))]}
source /apps/easybuild/software/Anaconda3/2023.09-0/etc/profile.d/conda.sh
set +u
conda activate /project/ikoutis/an57/conda_envs/torch-cuda
set -u
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$SLURM_SUBMIT_DIR:${PYTHONPATH:-}"
OUT="Geometry of Mixed-Loss/results/lr_history_counterfactual/$POLICY/seed$SEED"
if [[ "$POLICY" == CE_only ]]; then
 python "Geometry of Mixed-Loss/experiments/ce_lr_counterfactual.py" --run_seed "$SEED" --out "$OUT"
else
 python "Geometry of Mixed-Loss/experiments/celnet_lr_counterfactual.py" --pairing_strategy "$POLICY" --run_seed "$SEED" --out "$OUT"
fi
