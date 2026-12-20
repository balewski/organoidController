#!/bin/bash
# Run one command of the V5 fit on a worker node through salloc.  Never computes on the login node.
#
#   salloc_v5.sh <results> <cpu|gpu> <minutes> <name> <command ...>
#
# cpu: shared_interactive QOS, 32 logical cores (1/8 of a node).
# gpu: shared_interactive QOS on a GPU node, 1 GPU and 32 logical cores per task (1/4 of a node each).
# V5_TASKS (default 1, at most 2 on a GPU node in this QOS) sets the number of tasks.
# V5_QOS=interactive takes a whole node instead (charged as a whole node).
# V5_CPUS (default 32) sets the logical cores per task.
# Each allocation is appended to <results>/slurm/ledger.txt for the node-hour budget.
set -euo pipefail
results=$(realpath "$1"); kind=$2; minutes=$3; name=$4; shift 4
here=$(dirname "$(realpath "$0")")
settings=${V5_SETTINGS:-$here/settings_stim_P006640_w0_r1.json}
account=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['slurm_account_'+sys.argv[2]])" "$settings" "$kind")
mkdir -p "$results/slurm"
module load pytorch >/dev/null 2>&1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
qos=${V5_QOS:-shared_interactive}
if [ "$kind" = gpu ]; then
  extra=(--constraint=gpu --qos="$qos" --gpus="${V5_TASKS:-1}")
else
  extra=(--constraint=cpu --qos="$qos")
fi
export V5_LEDGER="$results/slurm/ledger.txt" V5_NAME="$name" V5_KIND="$kind"
tasks=${V5_TASKS:-1}
step=(--ntasks="$tasks" --cpu-bind=none)
if [ "$kind" = gpu ]; then step+=(--gpus-per-task=1); fi
export V5_STEP="${step[*]}"
salloc --no-bell --job-name="v5_$name" --account="$account" "${extra[@]}" --nodes=1 --ntasks="$tasks" \
  --cpus-per-task="${V5_CPUS:-32}" --time="$minutes" \
  bash -c 'echo "$SLURM_JOB_ID $V5_KIND $V5_NAME $(date -u +%FT%TZ)" >> "$V5_LEDGER"; cd "$0"; srun $V5_STEP "$@"' "$here" "$@"
