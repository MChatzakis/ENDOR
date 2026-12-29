#!/usr/bin/env bash
# Submit from the repository root, with the resources and time limit for your cluster:
#   sbatch --cpus-per-task=128 --mem=0 --time=7-00:00:00 --exclusive \
#     experiments/slurm/reproduce_paper.sbatch /path/to/endor-storage
# The compute node needs internet access for dependency installation and dataset downloads.
#SBATCH --job-name=endor-reproduce
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail

if [[ $# != 1 ]]; then
    echo "Usage: sbatch [Slurm options] experiments/slurm/reproduce_paper.sbatch STORAGE_DIRECTORY" >&2
    exit 2
fi
cd "$SLURM_SUBMIT_DIR"
if [[ ! -f experiments/reproduce_paper.sh ]]; then
    echo "Submit this job from the repository root" >&2
    exit 2
fi

# Use the allocated CPUs unless the submitter explicitly selected a thread count.
export ENDOR_THREADS=${ENDOR_THREADS:-${SLURM_CPUS_PER_TASK:-$(nproc)}}
echo "Job $SLURM_JOB_ID on $(hostname), using $ENDOR_THREADS threads"
bash experiments/reproduce_paper.sh "$1"
