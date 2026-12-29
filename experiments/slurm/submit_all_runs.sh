#!/usr/bin/env bash
# Submits the benchmark's runs for several datasets at once: each dataset's run jobs
# (experiments/slurm/submit_runs.sh: seven, or fourteen on DEEP100M and T2I100M), all queued together, each on its own whole node. T2I100M goes
# to the large-memory partition (ncpum, 503 GB): with HNSW_M=64 some of its methods need more than
# an ncpu node's 247 GB. A dataset's shared indexes must be created first
# (experiments/slurm/create_indexes.sbatch).
#
# How to run (from any folder):
#   bash experiments/slurm/submit_all_runs.sh                    # all ten datasets
#   bash experiments/slurm/submit_all_runs.sh GLOVE1M DEEP10M    # only these
# To start a dataset after its index job instead, use submit_runs.sh with --dependency=afterok:<job>.
set -euo pipefail

# Every relative path below starts at the repository root.
cd "$(dirname "$0")/../.."

DATASETS="${*:-GLOVE1M GIST1M DEEP10M T2I10M MSMARCO8M UCASELAW7M DEEP50M T2I50M DEEP100M T2I100M}"
for DATASET in $DATASETS; do
    if [[ "$DATASET" == T2I100M ]]; then
        bash experiments/slurm/submit_runs.sh "$DATASET" -p ncpum
    else
        bash experiments/slurm/submit_runs.sh "$DATASET"
    fi
done
