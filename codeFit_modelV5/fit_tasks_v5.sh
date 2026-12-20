#!/bin/bash
# Run one latent fit per Slurm task inside an allocation.  Task k takes spec k.
#
#   srun --ntasks=K --gpus-per-task=1 fit_tasks_v5.sh <results> <latent_dim> <minutes> spec0 spec1 ...
#
# A spec is a seed, or seed@settings.json for a fit with other settings.
# V5_FIT_ARGS holds extra arguments for fit_v5.py, for example --extend.
set -euo pipefail
results=$1; dim=$2; minutes=$3; shift 3
specs=("$@")
spec=${specs[${SLURM_PROCID:-0}]}
seed=${spec%%@*}
settings=()
if [[ "$spec" == *@* ]]; then settings=(--settings "${spec#*@}"); fi
here=$(dirname "$(realpath "$0")")
cd "$here"
echo "task ${SLURM_PROCID:-0} on $(hostname): spec $spec, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}, $(nvidia-smi -L 2>/dev/null | head -1)"
exec python fit_v5.py --results "$results" --latent-dim "$dim" --seed "$seed" --device cuda --threads 16 \
  --minutes "$minutes" "${settings[@]}" ${V5_FIT_ARGS:-}
