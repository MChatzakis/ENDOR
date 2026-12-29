#!/usr/bin/env bash
# Run every ENDOR variant on 10,000 GloVe vectors, with small training and tuning sets.
# This checks the workflow; its measurements are not benchmark results.
# Usage: bash experiments/quick-test.sh STORAGE_DIRECTORY
# ENDOR_THREADS controls parallelism. ENDOR_GLOVE_INPUT can name another GloVe text file.
# ENDOR_DEPS_DIR and ENDOR_TORCH_ENV_DIRECTORY can name existing installations;
# ENDOR_SKIP_DEPENDENCY_INSTALL=1 uses them without running the installer.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# != 1 || "$1" == --help ]]; then
    echo "Usage: bash experiments/quick-test.sh STORAGE_DIRECTORY"
    echo "Installs dependencies and runs every method on a small GloVe dataset."
    if [[ $# == 1 && "$1" == --help ]]; then exit 0; fi
    exit 2
fi

THREADS=${ENDOR_THREADS:-$(nproc)}
if [[ ! "$THREADS" =~ ^[1-9][0-9]*$ ]]; then
    echo "ENDOR_THREADS must be a positive integer" >&2
    exit 2
fi
ROOT=$(realpath -m "$1")
mkdir -p "$ROOT"
RUN_DIR=$(mktemp -d "$ROOT/quick-test-XXXXXXXX")
DEPS=$(realpath -m "${ENDOR_DEPS_DIR:-$ROOT/deps}")
BUILD="$ROOT/build"
TORCH_ENV=${ENDOR_TORCH_ENV_DIRECTORY:-$BUILD/venvs/torch}
CONFIG="$RUN_DIR/quick-test.conf"
echo "Quick-test directory: $RUN_DIR"

# Each run gets its own data, indexes, work and results; builds and dependencies are reused.
{
    printf 'source %q\n' "$(pwd)/experiments/endor.conf"
    printf 'DATA_DIR=%q\n' "$RUN_DIR/data"
    printf 'INDEX_DIR=%q\n' "$RUN_DIR/index"
    printf 'WORK_DIR=%q\n' "$RUN_DIR/work"
    printf 'RESULTS_DIR=%q\n' "$RUN_DIR/results"
    printf 'BUILD_DIR=%q\n' "$BUILD"
    printf 'TORCH_ENV_DIRECTORY=%q\n' "$TORCH_ENV"
    printf 'DEPENDENCY_PREFIXES=%q\n' "$DEPS"
    printf 'BUILD_JOBS=%s\nINDEX_THREADS=%s\nSEARCH_THREADS=%s\n' "$THREADS" "$THREADS" "$THREADS"
    cat <<'EOF_CONFIG'
DATASETS=GLOVE10K
METHODS="$METHODS PiP-faiss Ada-Ef-faiss ANNiE-simple-faiss ANNiE-quantile-faiss"
for METHOD in $METHODS; do LEARNING_QUERIES[$METHOD]=128; done
TUNING_QUERIES=128
VALIDATION_QUERIES=16
TESTING_QUERIES=16
TESTING_WORKLOADS=default
NUM_EXPERIMENTS=1
K_VALUES=10
TARGET_RECALLS=0.9
TUNING_TARGET_RECALLS=0.9
HNSW_M=16
HNSW_EF_CONSTRUCTION=100
HNSW_EF_SEARCH=500
IVF_NLIST=16
IVF_NPROBE=16
METHOD_SETTINGS[ADAEF_NUM_BINS]=7
METHOD_SETTINGS[LIRA_EPOCHS]=3
METHOD_SETTINGS[LIRA_BASE_FRACTION]=0.1
METHOD_SETTINGS[LIRA_THRESHOLDS]="-1 0.1 0.5 0.9 1"
METHOD_SETTINGS[LAET_ROUNDS]=3
METHOD_SETTINGS[LAET_MULTIPLIERS]="0.5 1 2"
METHOD_SETTINGS[LAET_HNSW_PREDICT_AFTER]="50 100"
METHOD_SETTINGS[LAET_IVF_PREDICT_AFTER]="1 4"
METHOD_SETTINGS[PCE_EPOCHS]=3
METHOD_SETTINGS[PCE_FACTOR_FIRST]=1
METHOD_SETTINGS[PCE_FACTOR_STEP]=1
METHOD_SETTINGS[PCE_FACTOR_LAST]=2
METHOD_SETTINGS[PCE_LOW_FACTORS]="0.1 0.5"
METHOD_SETTINGS[PIP_EF_SEARCH]="10 50 100"
METHOD_SETTINGS[PIP_PATIENCE]="2 10"
METHOD_SETTINGS[PIP_SATURATION]="0.9 1"
METHOD_SETTINGS[AUNCEL_MULTIPLIERS]="1 2"
METHOD_SETTINGS[AUNCEL_MARGINS]="0 1"
METHOD_SETTINGS[QBAT_FACTORS]="0.5 1 2"
METHOD_SETTINGS[DARTH_ROUNDS]=3
METHOD_SETTINGS[PEE_PATIENCE]="1 4"
METHOD_SETTINGS[PEE_TOLERANCE]="0.5 1"
METHOD_SETTINGS[SPANN_EPSILONS]="0 0.01 0.1 1"
EOF_CONFIG
} > "$CONFIG"
# The runners run under NUMA_POLICY (numactl --interleave=all, experiments/endor.conf) where
# numactl works; elsewhere (not installed, or not permitted, as in a Docker container without
# --cap-add SYS_NICE) directly, as a quick test checks results, not timings.
if ! numactl --interleave=all true > /dev/null 2>&1; then
    echo 'NUMA_POLICY=""' >> "$CONFIG"
fi

# Install and build first, then prepare the small dataset and run the complete method list.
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
ENDOR_SKIP_BUILD=0 bash experiments/build_endor.sh "$CONFIG" 2>&1 | tee "$RUN_DIR/build.log"
if [[ -n "${ENDOR_GLOVE_INPUT:-}" ]]; then
    python scripts/prepare_quick_test.py "$RUN_DIR/data" "$ENDOR_GLOVE_INPUT" 2>&1 | tee "$RUN_DIR/data.log"
else
    python scripts/prepare_quick_test.py "$RUN_DIR/data" 2>&1 | tee "$RUN_DIR/data.log"
fi
ENDOR_SKIP_BUILD=1 bash experiments/run_endor.sh "$CONFIG" 2>&1 | tee "$RUN_DIR/sweep.log"

# A successful process is not enough: every variant must have written a testing result.
source "$CONFIG"
for METHOD in $METHODS; do
    if ! compgen -G "$RESULTS_DIR/$METHOD/GLOVE10K/k10/*testing-default*.json" > /dev/null; then
        echo "Missing testing result for $METHOD" >&2
        exit 1
    fi
    for METADATA in "$RESULTS_DIR/$METHOD/GLOVE10K/k10/"*testing-default*.json; do
        STEM=${METADATA%.json}
        if [[ ! -s "$STEM.csv" || ! -s "${STEM}_ids.csv" || ! -s "${STEM}_preparation.csv" ]]; then
            echo "Incomplete testing result for $METHOD: $STEM" >&2
            exit 1
        fi
    done
done
python scripts/tests/validate_endor_results.py "$DATA_DIR" "$RESULTS_DIR" --summary "$RUN_DIR/validation.csv" 2>&1 | tee "$RUN_DIR/validation.log"
echo "Quick-test passed for all methods. Artifacts: $RUN_DIR"
