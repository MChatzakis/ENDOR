#!/usr/bin/env bash
# Builds every shared index of every dataset in DATASETS ahead of the runs, into INDEX_DIR: the
# Faiss IVF index, the Faiss HNSW graph and the hnswlib HNSW graph, by each dataset's metric, with
# the config's IVF_NLIST, HNSW_M and HNSW_EF_CONSTRUCTION. An index that already exists is only
# loaded and checked. Nothing is searched. Each dataset's build times (index construction only)
# are added to INDEX_DIR/index_build_times.csv.
#
# How to run (from any folder; a relative config path starts at the repository root):
#   bash experiments/create_all_indexes.sh                                  # experiments/endor.conf
#   bash experiments/create_all_indexes.sh experiments/endor.conf T2I50M T2I100M   # only the datasets named after the config
#   bash experiments/create_all_indexes.sh my_run.conf                      # another config
#   bash experiments/create_all_indexes.sh --help
# Running it is optional: each runner builds the indexes it needs the first time, into the same
# files. The program is src/endor/index_builder/endor_create_all_indexes.cpp.
set -euo pipefail

# Every relative path below starts at the repository root.
cd "$(dirname "$0")/.."

if [[ "${1:-}" == --help ]]; then
    echo "Usage: $0 [CONFIG_FILE] [DATASET ...]"
    echo "Defaults: experiments/endor.conf and its DATASETS."
    exit 0
fi

# The config comes first; datasets named after it replace the config's DATASETS.
CONFIG=${1:-experiments/endor.conf}
if [[ $# -gt 0 ]]; then shift; fi
source "$CONFIG"
if [[ $# -gt 0 ]]; then DATASETS="$*"; fi

# The same threads as experiments/run_endor.sh, so an index is the one a runner would build.
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT="$BUILD_JOBS" OMP_MAX_ACTIVE_LEVELS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1

# The shared Faiss and the index programs, built as experiments/build_endor.sh builds them. With
# ENDOR_SKIP_BUILD=1, as there, nothing is compiled: the index program must be built already.
FAISS_PREFIX=$(realpath -m "$BUILD_DIR/faiss/install")
if [[ "${ENDOR_SKIP_BUILD:-}" == 1 ]]; then
    echo "Not building (ENDOR_SKIP_BUILD=1)"
    if [[ ! -x "$BUILD_DIR/index_builder/endor_create_all_indexes" ]]; then
        echo "Not built: $BUILD_DIR/index_builder/endor_create_all_indexes (build without ENDOR_SKIP_BUILD first)" >&2
        exit 2
    fi
else
    echo "Configuring faiss"
    cmake -S src/commons/faiss -B "$BUILD_DIR/faiss" -C src/endor/endor_faiss_options.cmake -DCMAKE_PREFIX_PATH="$DEPENDENCY_PREFIXES"
    echo "Building faiss"
    cmake --build "$BUILD_DIR/faiss" --target faiss -j "$BUILD_JOBS"
    cmake --install "$BUILD_DIR/faiss" --prefix "$FAISS_PREFIX"
    echo "Configuring the index programs"
    cmake -S src/endor/index_builder -B "$BUILD_DIR/index_builder" -DCMAKE_PREFIX_PATH="$FAISS_PREFIX;$DEPENDENCY_PREFIXES"
    echo "Building the index programs"
    cmake --build "$BUILD_DIR/index_builder" --target endor_build_index endor_create_all_indexes -j "$BUILD_JOBS"
fi

for DATASET in $DATASETS; do
    # Sets RUNNER_OPTIONS, the runners' command line, for this dataset. The program reads its
    # index settings from it, as the runners do; it needs no learning queries. It also adds the
    # dataset's build times to INDEX_DIR/index_build_times.csv, one row per dataset and run.
    source experiments/runner_options.sh
    echo "Creating the indexes of $DATASET"
    # Under the config's NUMA_POLICY, as the runners run (experiments/run_endor.sh).
    $NUMA_POLICY "$BUILD_DIR/index_builder/endor_create_all_indexes" "${RUNNER_OPTIONS[@]}" --learning_queries 0
done
