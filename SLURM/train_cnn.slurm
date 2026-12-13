#!/bin/bash
#SBATCH --job-name=meatboy-cnn
#SBATCH --clusters=wice
#SBATCH --partition=gpu_a100_debug
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem-per-cpu=8000M
#SBATCH --time=00:15:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -euo pipefail

# The VS Code Tunnel is for editing. This batch job is where GPU training runs.
module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
module load matplotlib

cd "${SLURM_SUBMIT_DIR}"

echo "Host: $(hostname)"
echo "Job: ${SLURM_JOB_ID:-unknown}"
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'); assert torch.cuda.is_available(), 'This Slurm job has no usable CUDA GPU.'"

LEVEL="${LEVEL:-2}"
EPISODES="${EPISODES:-10000}"
NUM_AGENTS="${NUM_AGENTS:-4}"
RESUME="${RESUME:-}"
resume_args=()
if [[ -n "$RESUME" ]]; then
    if [[ "$RESUME" == "auto" ]]; then
        resume_args+=(--resume)
    else
        resume_args+=(--resume "$RESUME")
    fi
fi

echo "Starting CNN DQN: level=$LEVEL episodes=$EPISODES agents=$NUM_AGENTS resume=${RESUME:-no}"
python train_dqn.py --architecture cnn --level "$LEVEL" --episodes "$EPISODES" --num-agents "$NUM_AGENTS" "${resume_args[@]}"
