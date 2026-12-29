#!/usr/bin/env bash
# Submits a dataset's whole sweep as run jobs (experiments/slurm/run_endor.sbatch), one group of
# methods each, so that each fits the partitions' 2-day limit with the tuning grids of
# experiments/endor.conf: seven groups, or fourteen (one method family each) on DEEP100M and
# T2I100M, whose searches and tuning take about ten times longer than on the 10M datasets. The
# variants that share preparation (REM-*, LAET-*, DARTH+*, ANNiE-*) stay in one group. The dataset's config is
# experiments/slurm/configs/<DATASET>.conf; the groups below replace its METHODS. Options after
# the dataset go to sbatch.
#
# How to run (from any folder):
#   bash experiments/slurm/submit_runs.sh DEEP10M
#   bash experiments/slurm/submit_runs.sh T2I100M -p ncpum --dependency=afterok:<its index job>
set -euo pipefail

# Every relative path below starts at the repository root, where the jobs must be submitted.
cd "$(dirname "$0")/../.."

if [[ $# -eq 0 ]]; then
    echo "Usage: $0 DATASET [SBATCH OPTION ...]" >&2
    exit 2
fi
DATASET=$1
shift
CONFIG=experiments/slurm/configs/$DATASET.conf
if [[ ! -f "$CONFIG" ]]; then
    echo "No config for $DATASET: $CONFIG" >&2
    exit 2
fi

if [[ "$DATASET" == DEEP100M || "$DATASET" == T2I100M ]]; then
    METHOD_GROUPS=(
        "Quake"
        "ConANN"
        "REM-IVF REM-HNSW"
        "Auncel"
        "LAET-IVF LAET-HNSW"
        "PCE-IVFPQ"
        "QBAT-IVF"
        "PatienceEE-IVF"
        "SPANN-IVF"
        "DARTH+-HNSW DARTH+-IVF DARTH+LB-HNSW DARTH+LB-IVF"
        "ANNiE-simple ANNiE-quantile"
        "ANNiE-simple-faiss ANNiE-quantile-faiss"
        "LIRA"
        "Ada-Ef Ada-Ef-faiss PiP PiP-faiss"
    )
else
    METHOD_GROUPS=(
        "Quake ConANN"
        "REM-IVF REM-HNSW"
        "Auncel"
        "LAET-IVF LAET-HNSW PCE-IVFPQ QBAT-IVF"
        "PatienceEE-IVF SPANN-IVF"
        "DARTH+-HNSW DARTH+-IVF DARTH+LB-HNSW DARTH+LB-IVF"
        "Ada-Ef ANNiE-simple ANNiE-quantile PiP LIRA PiP-faiss Ada-Ef-faiss ANNiE-simple-faiss ANNiE-quantile-faiss"
    )
fi
for i in "${!METHOD_GROUPS[@]}"; do
    JOB=$(sbatch --parsable --job-name="run-$DATASET-$((i + 1))" "$@" experiments/slurm/run_endor.sbatch "$CONFIG" ${METHOD_GROUPS[$i]})
    echo "run-$DATASET-$((i + 1)) -> job $JOB: ${METHOD_GROUPS[$i]}"
done
