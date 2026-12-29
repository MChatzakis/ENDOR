#!/usr/bin/env bash
# Runs the benchmark (experiments/run_endor.sh) on one whole node. It compiles nothing
# (ENDOR_SKIP_BUILD=1) and expects the shared indexes to be created already
# (experiments/slurm/create_indexes.sbatch), so that several of these jobs can run at once.
# Its arguments are run_endor.sh's: a config, then methods (default: the config's METHODS).
#
# How to run, from the repository root (the job runs in the folder it is submitted from):
#   sbatch experiments/slurm/run_endor.sbatch experiments/endor.conf REM-HNSW REM-IVF
# To run some datasets only, write a small config that overrides them (README "Running the
# benchmark"), for example glove.conf:
#   source experiments/endor.conf
#   DATASETS=GLOVE1M
# then: sbatch --job-name=run-GLOVE1M experiments/slurm/run_endor.sbatch glove.conf
# Jobs that run at the same time must not run the same method on the same dataset. Keep the
# variants that share preparation (ANNiE-*, DARTH+*, LAET-*, REM-*) in one job: a job is a sweep.
# Another partition or time limit given to sbatch (-p ncpum, --time=...) replaces the one below.
#SBATCH --job-name=endor-run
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

cd "$SLURM_SUBMIT_DIR"
if [[ ! -f experiments/run_endor.sh ]]; then
    echo "Submit this job from the repository root" >&2
    exit 2
fi

echo "Job $SLURM_JOB_ID on $(hostname), $(nproc) cores, started $(date --iso-8601=seconds): $*"
bash experiments/run_endor.sh "$@"
echo "Finished $(date --iso-8601=seconds)"
