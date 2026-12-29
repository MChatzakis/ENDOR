#!/usr/bin/env bash
# Submit from the repository root with the resources your cluster requires:
#   sbatch --cpus-per-task=4 experiments/slurm/quick-test.sbatch /path/to/quick-test-storage
# The compute node needs internet access when dependencies have to be installed.
#SBATCH --job-name=endor-quick-test
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail

if [[ $# != 1 ]]; then
    echo "Usage: sbatch [Slurm options] experiments/slurm/quick-test.sbatch STORAGE_DIRECTORY" >&2
    exit 2
fi
cd "$SLURM_SUBMIT_DIR"
if [[ ! -f experiments/quick-test.sh ]]; then
    echo "Submit this job from the repository root" >&2
    exit 2
fi
export ENDOR_THREADS=${ENDOR_THREADS:-${SLURM_CPUS_PER_TASK:-$(nproc)}}
echo "Job $SLURM_JOB_ID on $(hostname), using $ENDOR_THREADS threads"
bash experiments/quick-test.sh "$1"
