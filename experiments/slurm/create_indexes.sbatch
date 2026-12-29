#!/usr/bin/env bash
# Creates the shared indexes of datasets (experiments/create_all_indexes.sh) on one whole node,
# with the config's INDEX_THREADS, into its INDEX_DIR (/path/to/endor/index). It
# compiles nothing (ENDOR_SKIP_BUILD=1): build first, once (experiments/slurm/build.sbatch, or
# experiments/build_endor.sh on the login node, whose CPU is of the same kind), so that several
# of these jobs, and runs, can use one build at the same time.
#
# How to run, from the repository root (the job runs in the folder it is submitted from), one
# dataset per job, since two jobs must not build the same dataset's indexes at the same time:
#   sbatch --job-name=index-GLOVE1M experiments/slurm/create_indexes.sbatch GLOVE1M
#   sbatch --job-name=index-GLOVE1M --dependency=afterok:<its data job> experiments/slurm/create_indexes.sbatch GLOVE1M
#SBATCH --job-name=endor-index
#SBATCH --partition=ncpu
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=2-00:00:00
#SBATCH --output=/path/to/endor/logs/%x-%j.out
set -euo pipefail

# The conda environment py-endor gives cmake and python3; the runners are built already.
export PATH=$HOME/miniforge3/envs/py-endor/bin:$PATH
export ENDOR_SKIP_BUILD=1

if [[ $# -eq 0 ]]; then
    echo "Name the datasets whose indexes to create" >&2
    exit 2
fi
cd "$SLURM_SUBMIT_DIR"
if [[ ! -f experiments/create_all_indexes.sh ]]; then
    echo "Submit this job from the repository root" >&2
    exit 2
fi

echo "Job $SLURM_JOB_ID on $(hostname), $(nproc) cores, started $(date --iso-8601=seconds): $*"
git rev-parse HEAD
git status --short
bash experiments/create_all_indexes.sh experiments/endor.conf "$@"
echo "Finished $(date --iso-8601=seconds)"
