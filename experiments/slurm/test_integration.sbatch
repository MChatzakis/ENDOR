#!/usr/bin/env bash
# The full test suite (scripts/tests/run_endor_integration.sh) on one whole compute node: the login node is
# only for compiling and light work. It builds every method into the usual build/ (nothing to do
# after experiments/slurm/build.sbatch), runs it on two small synthetic datasets and checks
# everything written. Real data is never used. Its data, indexes and results stay in
# /path/to/endor/tests/endor-integration.XXXXXX, since a node's /tmp goes away with
# the job. Known issue: on these compute nodes the suite stops at step 3, because the memusage of
# its tiny test processes reads 0 (README "On a Slurm cluster").
#
# How to run, from the repository root (the job runs in the folder it is submitted from):
#   sbatch experiments/slurm/test_integration.sbatch
# Do not run it while other jobs use build/ (it may rebuild what changed).
#SBATCH --job-name=endor-tests
#SBATCH --partition=ncpu
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --output=/path/to/endor/logs/%x-%j.out
set -euo pipefail

# The conda environment py-endor gives cmake and python3; the compiler is the system's.
export PATH=$HOME/miniforge3/envs/py-endor/bin:$PATH
export TMPDIR=/path/to/endor/tests
mkdir -p "$TMPDIR"

cd "$SLURM_SUBMIT_DIR"
if [[ ! -f scripts/tests/run_endor_integration.sh ]]; then
    echo "Submit this job from the repository root" >&2
    exit 2
fi

echo "Job $SLURM_JOB_ID on $(hostname), $(nproc) cores, started $(date --iso-8601=seconds)"
git rev-parse HEAD
git status --short
bash scripts/tests/run_endor_integration.sh
echo "Finished $(date --iso-8601=seconds)"
