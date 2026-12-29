#!/usr/bin/env bash
# Builds the selected Endor methods, then runs them one at a time on every dataset in DATASETS.
#
# How to run (from any folder; a relative config path starts at the repository root):
#   bash experiments/run_endor.sh                               # the whole of experiments/endor.conf
#   bash experiments/run_endor.sh experiments/endor.conf PiP    # only the methods named after the config
#   bash experiments/run_endor.sh my_run.conf                   # another config
#   bash experiments/run_endor.sh --help
#
# To change a run, write a small config that overrides what you need, for example:
#   source experiments/endor.conf
#   K_VALUES=100
#   METHODS="REM-HNSW PiP"
#
# How it works: each runner is a program that does everything for one dataset:
# fresh preparation (written under WORK_DIR), tuning, the whole k/target sweep, and the result
# files (in RESULTS_DIR). It runs in the foreground, so one method finishes before the
# next starts, and a failure stops the sweep. Related variants share identical preparation within a sweep; new sweeps rebuild it.
#
# To add a method: add a line to the table below and to the table in
# experiments/build_endor.sh, then add the method to METHODS in experiments/endor.conf.
set -euo pipefail

# Every relative path below starts at the repository root.
cd "$(dirname "$0")/.."

if [[ "${1:-}" == --help ]]; then
    echo "Usage: $0 [CONFIG_FILE] [METHOD ...]"
    echo "Defaults: experiments/endor.conf and its METHODS, run in that order."
    exit 0
fi

# The config comes first; methods named after it replace the config's METHODS.
CONFIG=${1:-experiments/endor.conf}
if [[ $# -gt 0 ]]; then shift; fi
source "$CONFIG"
if [[ $# -gt 0 ]]; then METHODS="$*"; fi

# Each search and BLAS call stays on one thread. The runners search SEARCH_THREADS queries at
# a time, and offline preparation may use up to BUILD_JOBS threads (ENDORPreparationThreads in
# src/endor/endor_runner.hpp), so OpenMP may start the larger of the two.
OMP_LIMIT=$BUILD_JOBS
if [[ "$SEARCH_THREADS" -gt "$OMP_LIMIT" ]]; then OMP_LIMIT=$SEARCH_THREADS; fi
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT="$OMP_LIMIT" OMP_MAX_ACTIVE_LEVELS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1

# Build every selected method before the first one runs, so a build error costs no search time.
# With ENDOR_SKIP_BUILD=1 it only checks that they are built (experiments/build_endor.sh).
bash experiments/build_endor.sh "$CONFIG" $METHODS

# Every runner runs under the config's NUMA_POLICY (numactl --interleave=all by default). Check
# that the command works before the first runner starts; on a machine without numactl, set
# NUMA_POLICY empty in the config.
$NUMA_POLICY true

# Related variants may reuse explicitly identified preparation during this sweep only.
# Keep manifests and producer artifacts for provenance; a new launch always gets a new scope.
mkdir -p "$WORK_DIR"
ENDOR_PREPARATION_SCOPE=$(mktemp -d "$WORK_DIR/sweep-XXXXXX")
export ENDOR_PREPARATION_SCOPE

# The sweep's record, RESULTS_DIR/sweeps/<scope name>.txt: the sources, machine, software, data
# and index files it ran with, then each runner's start and wall time. Every result's JSON names
# its scope as "sweep". A record without a "Sweep finished" line is of a sweep that stopped.
mkdir -p "$RESULTS_DIR/sweeps"
RECORD="$RESULTS_DIR/sweeps/$(basename "$ENDOR_PREPARATION_SCOPE").txt"
# Nothing in the record stops the sweep: a missing tool or file leaves its error message there.
set +e
{
    echo "Sweep started $(date --iso-8601=seconds): config $CONFIG, methods $METHODS"
    echo "== Sources: the commit and the files changed since it"
    if git rev-parse --is-inside-work-tree > /dev/null 2>&1; then
        git rev-parse HEAD
        git status --short
    else
        echo "Source snapshot commit: ${ENDOR_SOURCE_COMMIT:-unknown}"
        echo "Git history and working-tree status are unavailable in this source snapshot."
    fi
    echo "== Machine"
    uname -a
    lscpu
    free -h
    echo "CPU frequency governor:"
    cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
    echo "CPUs this launch may run on:"
    taskset -cp $$
    echo "Memory policy of the runners (NUMA_POLICY=$NUMA_POLICY):"
    $NUMA_POLICY numactl --show
    numactl --hardware
    echo "Automatic NUMA balancing (kernel.numa_balancing, 1: on):"
    cat /proc/sys/kernel/numa_balancing
    echo "== Software (CMake builds with c++ unless CXX is set)"
    c++ --version
    echo "DEPENDENCY_PREFIXES=$DEPENDENCY_PREFIXES"
    echo "ENDOR_SKIP_BUILD=${ENDOR_SKIP_BUILD:-} (1: the runners were built before this launch)"
    # The CPU-only PyTorch environment whose libtorch Quake, LIRA and PCE-IVFPQ link.
    TORCH_ENV_DIRECTORY=${TORCH_ENV_DIRECTORY:-$BUILD_DIR/venvs/torch}
    echo "Python packages of $TORCH_ENV_DIRECTORY:"
    "$TORCH_ENV_DIRECTORY/bin/python" -m pip list --format=freeze
    echo "== Data files"
    for DATASET in $DATASETS; do
        ls -lR --time-style=full-iso "$DATA_DIR/$DATASET"
    done
    echo "== Index files"
    ls -lR --time-style=full-iso "$INDEX_DIR"
    cat "$INDEX_DIR/index_build_times.csv"
} > "$RECORD" 2>&1
set -e

for METHOD in $METHODS; do
    # The method table: each method's runner, under $BUILD_DIR.
    case "$METHOD" in
        Quake) RUNNER=Quake/endor_quake_runner ;;
        ConANN) RUNNER=ConANN/endor_conann_runner ;;
        Ada-Ef) RUNNER=Ada-Ef/endor_ada_ef_runner ;;
        Ada-Ef-faiss) RUNNER=Ada-Ef-faiss/endor_ada_ef_faiss_runner ;;
        ANNiE-simple) RUNNER=ANNiE/endor_annie_simple_runner ;;
        ANNiE-quantile) RUNNER=ANNiE/endor_annie_quantile_runner ;;
        ANNiE-simple-faiss) RUNNER=ANNiE-faiss/endor_annie_simple_faiss_runner ;;
        ANNiE-quantile-faiss) RUNNER=ANNiE-faiss/endor_annie_quantile_faiss_runner ;;
        REM-HNSW) RUNNER=REM/endor_rem_hnsw_runner ;;
        REM-IVF) RUNNER=REM/endor_rem_ivf_runner ;;
        PiP) RUNNER=PiP/endor_pip_runner ;;
        PiP-faiss) RUNNER=PiP-faiss/endor_pip_faiss_runner ;;
        LIRA) RUNNER=LIRA/endor_lira_runner ;;
        LAET-IVF) RUNNER=LAET/endor_laet_ivf_runner ;;
        LAET-HNSW) RUNNER=LAET/endor_laet_hnsw_runner ;;
        Auncel) RUNNER=Auncel/endor_auncel_runner ;;
        PCE-IVFPQ) RUNNER=PCE-IVFPQ/endor_pce_ivfpq_runner ;;
        QBAT-IVF) RUNNER=QBAT/endor_qbat_ivf_runner ;;
        DARTH+-HNSW) RUNNER=DARTH/endor_darth_plus_hnsw_runner ;;
        DARTH+-IVF) RUNNER=DARTH/endor_darth_plus_ivf_runner ;;
        DARTH+LB-HNSW) RUNNER=DARTH/endor_darth_plus_lb_hnsw_runner ;;
        DARTH+LB-IVF) RUNNER=DARTH/endor_darth_plus_lb_ivf_runner ;;
        PatienceEE-IVF) RUNNER=PatienceEE/endor_patienceee_ivf_runner ;;
        SPANN-IVF) RUNNER=SPANN/endor_spann_ivf_runner ;;
        *) echo "No Endor runner for method: $METHOD" >&2; exit 2 ;;
    esac

    # The libraries the runner loads (BLAS, LightGBM, libtorch, ...), for the record.
    echo "== $METHOD: libraries of $RUNNER" >> "$RECORD"
    ldd "$BUILD_DIR/$RUNNER" >> "$RECORD" || true

    for DATASET in $DATASETS; do
        # Sets RUNNER_OPTIONS, the runner's command line, for this dataset.
        source experiments/runner_options.sh
        echo "Running $METHOD / $DATASET"
        echo "$METHOD / $DATASET started $(date --iso-8601=seconds)" >> "$RECORD"
        START=$SECONDS
        $NUMA_POLICY "$BUILD_DIR/$RUNNER" "${RUNNER_OPTIONS[@]}" --learning_queries "${LEARNING_QUERIES[$METHOD]}"
        echo "$METHOD / $DATASET finished after $((SECONDS - START)) s (whole process)" >> "$RECORD"
    done
    echo "Finished method: $METHOD"
done
echo "Sweep finished $(date --iso-8601=seconds)" >> "$RECORD"
