#!/usr/bin/env bash
# Downloads the raw files of datasets (scripts/download_raw.py) into RAW_DIR, under
# /path/to/endor/raw, ahead of their experiments/slurm/prepare_datasets.sbatch
# jobs. A download needs no whole node: this job takes two cores of a shared one. Each attempt
# continues where the last stopped; after the last one, the job fails, so the preparation jobs
# that wait for it (--dependency=afterok) do not start.
#
# How to run, from the repository root (the job runs in the folder it is submitted from):
#   sbatch experiments/slurm/download_raw.sbatch DEEP100M    # DEEP10M's and DEEP50M's rows too
# experiments/slurm/prepare_datasets.sbatch lists the order of the jobs.
#SBATCH --job-name=endor-download
#SBATCH --partition=ncpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=1-00:00:00
#SBATCH --output=/path/to/endor/logs/%x-%j.out
set -euo pipefail

# The conda environment with requirements.txt and hephaestus.
PYTHON=$HOME/miniforge3/envs/py-endor/bin/python
ATTEMPTS=5
# Hugging Face's own cache (MSMARCO8M), on scratch rather than in the home folder. Its Xet
# downloads fail from this cluster (cas-server.xethub.hf.co: "error sending request", even for a
# 100 KB file), so files come over plain HTTP.
export HF_HOME=/path/to/endor/raw/huggingface/cache
export HF_HUB_DISABLE_XET=1

if [[ $# -eq 0 ]]; then
    echo "Name the datasets to download, from those of scripts/dataset_organizer.py" >&2
    exit 2
fi
cd "$SLURM_SUBMIT_DIR"
if [[ ! -f scripts/download_raw.py ]]; then
    echo "Submit this job from the repository root" >&2
    exit 2
fi

echo "Job $SLURM_JOB_ID on $(hostname), started $(date --iso-8601=seconds): $*"
for ATTEMPT in $(seq "$ATTEMPTS"); do
    if "$PYTHON" -u scripts/download_raw.py "$@"; then
        echo "Finished $(date --iso-8601=seconds)"
        exit 0
    fi
    echo "Attempt $ATTEMPT of $ATTEMPTS stopped $(date --iso-8601=seconds)"
    sleep 60
done
exit 1
