#!/usr/bin/env bash
# Writes generated/query.default.rc.txt (the RC of every default testing query) for datasets whose
# workloads exist already (scripts/default_rc.py), on one whole node. New workload generations
# write it themselves (query_generator.generate_workloads).
#
# How to run, from the repository root:
#   sbatch experiments/slurm/default_rc.sbatch GLOVE1M DEEP10M
#SBATCH --job-name=endor-default-rc
#SBATCH --partition=ncpu
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=06:00:00
#SBATCH --output=/path/to/endor/logs/%x-%j.out
set -euo pipefail

PYTHON=$HOME/miniforge3/envs/py-endor/bin/python
cd "$SLURM_SUBMIT_DIR"
echo "Job $SLURM_JOB_ID on $(hostname), started $(date --iso-8601=seconds): $*"
"$PYTHON" -u scripts/default_rc.py "$@"
echo "Finished $(date --iso-8601=seconds)"
