#!/usr/bin/env bash
# Reproduce the full benchmark on a dedicated Linux machine or a Slurm compute node.
# Usage: bash experiments/reproduce_paper.sh /path/with/ample/storage
# ENDOR_THREADS can override the number of available cores (the paper used 128).
# ENDOR_DEPS_DIR and ENDOR_TORCH_ENV_DIRECTORY can name existing installations;
# ENDOR_SKIP_DEPENDENCY_INSTALL=1 uses them without running the installer.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# != 1 || "$1" == --help ]]; then
    echo "Usage: bash experiments/reproduce_paper.sh STORAGE_DIRECTORY"
    echo "Installs dependencies, prepares datasets, runs the full sweep and generates plots."
    echo "Set ENDOR_THREADS to choose the core count; use a dedicated machine or compute node."
    if [[ $# == 1 && "$1" == --help ]]; then exit 0; fi
    exit 2
fi

# The paper's datasets, plus the four Faiss-graph ports used in its comparisons.
DATASETS="GIST1M UCASELAW7M DEEP10M DEEP50M DEEP100M GLOVE1M MSMARCO8M T2I10M T2I50M T2I100M"
EXTRA_METHODS="PiP-faiss Ada-Ef-faiss ANNiE-simple-faiss ANNiE-quantile-faiss"
THREADS=${ENDOR_THREADS:-$(nproc)}
if [[ ! "$THREADS" =~ ^[1-9][0-9]*$ ]]; then
    echo "ENDOR_THREADS must be a positive integer" >&2
    exit 2
fi

# Keep each run separate; downloaded and prepared datasets and dependencies can be reused.
ROOT=$(realpath -m "$1")
mkdir -p "$ROOT"
RUN_DIR=$(mktemp -d "$ROOT/run-XXXXXXXX")
DEPS=$(realpath -m "${ENDOR_DEPS_DIR:-$ROOT/deps}")
DATA="$ROOT/processed"
TORCH_ENV=${ENDOR_TORCH_ENV_DIRECTORY:-$RUN_DIR/build/venvs/torch}
mkdir -p "$RUN_DIR/experiments"
cp experiments/endor.conf "$RUN_DIR/experiments/base.conf"
{
    printf 'source %q\n' "$RUN_DIR/experiments/base.conf"
    printf 'DATASETS=%q\n' "$DATASETS"
    printf 'METHODS="$METHODS %s"\n' "$EXTRA_METHODS"
    printf 'DATA_DIR=%q\n' "$DATA"
    printf 'INDEX_DIR=%q\n' "$RUN_DIR/index"
    printf 'WORK_DIR=%q\n' "$RUN_DIR/work"
    printf 'RESULTS_DIR=%q\n' "$RUN_DIR/results"
    printf 'BUILD_DIR=%q\n' "$RUN_DIR/build"
    printf 'TORCH_ENV_DIRECTORY=%q\n' "$TORCH_ENV"
    printf 'DEPENDENCY_PREFIXES=%q\n' "$DEPS"
    printf 'BUILD_JOBS=%s\nINDEX_THREADS=%s\nSEARCH_THREADS=%s\n' "$THREADS" "$THREADS" "$THREADS"
} > "$RUN_DIR/experiments/endor.conf"
CONFIG="$RUN_DIR/experiments/endor.conf"
echo "Run directory: $RUN_DIR"
# The runners will run under the config's NUMA_POLICY (numactl --interleave=all): check now that
# it works, not after hours of downloads. Without numactl, install it, or set NUMA_POLICY empty in
# experiments/endor.conf (the timings may then vary from one runner to the next).
(source "$CONFIG"; $NUMA_POLICY true)
if git rev-parse --is-inside-work-tree > /dev/null 2>&1; then
    git rev-parse HEAD > "$RUN_DIR/commit.txt"
    git status --short > "$RUN_DIR/git-status.txt"
    git diff HEAD > "$RUN_DIR/source.patch"
else
    printf '%s\n' "${ENDOR_SOURCE_COMMIT:-unknown}" > "$RUN_DIR/commit.txt"
    echo "No Git history in this source snapshot; retain the image and its build context." > "$RUN_DIR/git-status.txt"
    echo "No Git diff available in this source snapshot." > "$RUN_DIR/source.patch"
fi

# Install and build before starting long downloads and preparation.
export ENDOR_INSTALL_JOBS="$THREADS"
if [[ "${ENDOR_SKIP_DEPENDENCY_INSTALL:-0}" == 1 ]]; then
    if [[ ! -x "$DEPS/python/bin/python" ]]; then
        echo "Missing installed Python: $DEPS/python/bin/python" >&2
        exit 2
    fi
    echo "Using installed dependencies from $DEPS" | tee "$RUN_DIR/install.log"
else
    bash experiments/install_dependencies.sh "$DEPS" 2>&1 | tee "$RUN_DIR/install.log"
fi
export PATH="$DEPS/python/bin:$PATH"
python -m pip freeze > "$RUN_DIR/python-packages.txt"
ENDOR_SKIP_BUILD=0 bash experiments/build_endor.sh "$CONFIG" 2>&1 | tee "$RUN_DIR/build.log"

# The organizer downloads missing files, creates the splits and exact ground truth, and
# generates the controlled-hardness workloads for GLOVE1M and DEEP10M.
export ENDOR_RAW_DIR="$ROOT/raw"
export ENDOR_DATA_DIR="$DATA"
export ENDOR_HF_DIR="$ROOT/raw/huggingface"
export ENDOR_DATA_THREADS="$THREADS"
export HF_HOME=${HF_HOME:-"$ENDOR_HF_DIR/cache"}
export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}
# Under the config's NUMA_POLICY, as experiments/slurm/prepare_datasets.sbatch runs it on the
# cluster, so that the exact ground truth uses the memory bandwidth of every NUMA node.
(source "$CONFIG"; $NUMA_POLICY python scripts/dataset_organizer.py $DATASETS) 2>&1 | tee "$RUN_DIR/data.log"

# Build indexes as needed, then fit, tune and evaluate all methods sequentially.
ENDOR_SKIP_BUILD=1 bash experiments/run_endor.sh "$CONFIG" 2>&1 | tee "$RUN_DIR/sweep.log"

# Execute the analysis on this run, preserving the original notebook in the repository.
python scripts/run_benchmark.py "$RUN_DIR" 2>&1 | tee "$RUN_DIR/analysis.log"
echo "Finished. Results, plots, configuration and logs are under $RUN_DIR"
