#!/usr/bin/env bash
# Builds the Endor runners (experiments/build_endor.sh) on one whole compute node, so that their
# -march=native targets the nodes that run them, with the config's BUILD_JOBS compiler workers.
# Then the index programs that experiments/create_all_indexes.sh runs. Nothing is searched.
#
# How to run, from the repository root (the job runs in the folder it is submitted from):
#   sbatch experiments/slurm/build.sbatch                              # METHODS and the Faiss-graph variants
#   sbatch experiments/slurm/build.sbatch experiments/endor.conf PiP   # only the methods named after the config
# Do not build into a BUILD_DIR that a running sweep uses (LLMs_dev.md, "Sweeps").
#SBATCH --job-name=endor-build
#SBATCH --partition=ncpu
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --output=/path/to/endor/logs/%x-%j.out
set -euo pipefail

# The conda environment py-endor gives cmake (3.31) and python3; the compiler is the system's.
export PATH=$HOME/miniforge3/envs/py-endor/bin:$PATH

cd "$SLURM_SUBMIT_DIR"
if [[ ! -f experiments/build_endor.sh ]]; then
    echo "Submit this job from the repository root" >&2
    exit 2
fi

# The config comes first; methods named after it replace the default list.
CONFIG=${1:-experiments/endor.conf}
if [[ $# -gt 0 ]]; then shift; fi
source "$CONFIG"
if [[ $# -eq 0 ]]; then set -- $METHODS PiP-faiss Ada-Ef-faiss ANNiE-simple-faiss ANNiE-quantile-faiss; fi

echo "Job $SLURM_JOB_ID on $(hostname), $(nproc) cores, started $(date --iso-8601=seconds)"
git rev-parse HEAD
git status --short
c++ --version | head -1
cmake --version | head -1

bash experiments/build_endor.sh "$CONFIG" "$@"
echo "Building the index programs"
cmake --build "$BUILD_DIR/index_builder" --target endor_build_index endor_create_all_indexes -j "$BUILD_JOBS"
echo "Finished $(date --iso-8601=seconds)"
