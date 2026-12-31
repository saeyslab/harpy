#!/usr/bin/env bash
# Run a command on one GPU of the cluster and wait for it, also from within another Slurm job.
# Usage: scripts/deep_features/gpu.sh COMMAND [ARGUMENTS]
# Set ACCOUNT, PARTITION or MINUTES to change the defaults.
set -euo pipefail

# the settings of the job this runs in, if any, would otherwise apply to the new job
for name in $(compgen -e | grep -E '^(SLURM|SBATCH|SRUN)_' || true); do
    unset "$name"
done
OMP_NUM_THREADS=8 exec srun --account="${ACCOUNT:-spatial_catalyst}" --partition="${PARTITION:-gpu_short}" \
    --gres=gpu:1 --cpus-per-task=8 --mem=32G --time="${MINUTES:-5}" --job-name=harpy_deep_features "$@"
