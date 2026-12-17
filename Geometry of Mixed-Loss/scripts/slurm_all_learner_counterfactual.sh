#!/bin/bash
#SBATCH --job-name=celnet-1b
#SBATCH --output=logs/celnet_1b_%A_%a.out
#SBATCH --error=logs/celnet_1b_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --account=dept_dms
#SBATCH --qos=high_dept_dms
#SBATCH --gres=gpu:a100_20g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=20:00:00
#SBATCH --array=0-5
set -euo pipefail
POLICIES=(AccDiff MWM_AccDiff)
SEEDS=(42 43 44)
POLICY=${POLICIES[$((SLURM_ARRAY_TASK_ID / 3))]}
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 3))]}
source /apps/easybuild/software/Anaconda3/2023.09-0/etc/profile.d/conda.sh
set +u
conda activate /project/ikoutis/an57/conda_envs/torch-cuda
set -u
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$SLURM_SUBMIT_DIR:${PYTHONPATH:-}"
python "Geometry of Mixed-Loss/experiments/celnet_all_learner_counterfactual.py" --config configs/diversity_mwm_acc_220r.yaml --pairing_strategy "$POLICY" --run_seed "$SEED" --out "Geometry of Mixed-Loss/results/all_learner_counterfactual/$POLICY/seed$SEED"
