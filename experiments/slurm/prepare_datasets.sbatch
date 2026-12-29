#!/usr/bin/env bash
# Prepares datasets on one whole node of the cluster with scripts/dataset_organizer.py, which
# downloads the raw files it is missing, writes the splits and their ground truth, and generates
# the hardness workloads (GLOVE1M and DEEP10M). Its paths (RAW_DIR, DATA_DIR, HF_DIR), at the top
# of that script, are all under /path/to/endor. The datasets named are prepared one
# after another. Files already there are kept, so a stopped job can simply be submitted again.
#
# How to run, from the repository root (the job runs in the folder it is submitted from): first
# download the raw files in a small job (experiments/slurm/download_raw.sbatch), then prepare each
# dataset on its own node once its download has finished:
#   mkdir -p /path/to/endor/logs    # once: Slurm writes each job's output there
#   DEEP=$(sbatch --parsable experiments/slurm/download_raw.sbatch DEEP100M)
#   for D in DEEP10M DEEP50M DEEP100M; do
#       sbatch --job-name=data-$D --dependency=afterok:$DEEP experiments/slurm/prepare_datasets.sbatch $D
#   done
# and the same for T2I100M (T2I10M, T2I50M, T2I100M), GIST1M, GLOVE1M, UCASELAW7M and MSMARCO8M.
# Without the download job first, the datasets of one family (DEEP10M, DEEP50M, DEEP100M; T2I10M,
# T2I50M, T2I100M) would extend the same partial raw file (download_rows) at the same time.
# A shorter time limit given to sbatch (--time=12:00:00) replaces the one below.
#
# The scripts use every core of the node (os.cpu_count()). The memory is interleaved over the
# node's 8 NUMA nodes, so the exact searches of the ground truth are not limited to the memory
# bandwidth of one. The ground truth holds the base vectors twice in memory: 160 GB for T2I100M,
# within an ncpu node's 247 GB.
#SBATCH --job-name=endor-data
#SBATCH --partition=ncpu
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=2-00:00:00
#SBATCH --output=/path/to/endor/logs/%x-%j.out
set -euo pipefail

# The conda environment with requirements.txt and hephaestus.
PYTHON=$HOME/miniforge3/envs/py-endor/bin/python
# Hugging Face's own cache (MSMARCO8M), on scratch rather than in the home folder, and plain
# HTTP downloads: Xet's fail from this cluster (experiments/slurm/download_raw.sbatch).
export HF_HOME=/path/to/endor/raw/huggingface/cache
export HF_HUB_DISABLE_XET=1

if [[ $# -eq 0 ]]; then
    echo "Name the datasets to prepare, from those of scripts/dataset_organizer.py" >&2
    exit 2
fi
cd "$SLURM_SUBMIT_DIR"
if [[ ! -f scripts/dataset_organizer.py ]]; then
    echo "Submit this job from the repository root" >&2
    exit 2
fi

# What the job ran with: the node, the sources and the Python packages that make the data.
echo "Job $SLURM_JOB_ID on $(hostname), $(nproc) cores, started $(date --iso-8601=seconds): $*"
git rev-parse HEAD
git status --short
"$PYTHON" -m pip list --format=freeze | grep -iE '^(numpy|faiss-cpu|jax|jaxlib|hephaestus)=='

numactl --interleave=all "$PYTHON" -u scripts/dataset_organizer.py "$@"
echo "Finished $(date --iso-8601=seconds)"
