#!/usr/bin/env bash
# The full test suite: builds every method, runs it on two small synthetic datasets, GLOVE1M
# (inner product) and DEEP10M (L2), and checks everything it writes. Real data is never used.
#
# How to run (from any folder; it takes no options):
#   bash scripts/tests/run_endor_integration.sh
#
# The steps, in order. Any failure stops the script:
#   1. the launcher test, with stand-ins for cmake and the runners;
#   2. the synthetic datasets and the test config;
#   3. the C++ unit tests;
#   4. every method in METHODS, twice: the second run must rebuild preparation and reuse shared indexes;
#   5. ten methods under tight effort ceilings, which must report unreachable targets.
#
# Data, indexes, preparation and results stay in a new $TMPDIR/endor-integration.XXXXXX (TMPDIR:
# /tmp unless set), printed at the end and not deleted, so a failure can be inspected. Binaries go
# to the usual build/.
#
# To test more methods or settings, change the config written in step 2.
set -euo pipefail

# Every relative path below starts at the repository root.
cd "$(dirname "$0")/../.."

# Step 1: the launcher test.
python3 scripts/tests/test_sequential_launchers.py

# Step 2: the synthetic datasets and the test config. The config keeps every method of
# experiments/endor.conf and overrides sizes, so that the whole suite runs on small indexes.
TEST_DIR=$(mktemp -d "${TMPDIR:-/tmp}/endor-integration.XXXXXX")
python3 scripts/tests/make_fixtures.py "$TEST_DIR/data"
cat > "$TEST_DIR/config.sh" <<EOF_CONFIG
source experiments/endor.conf
DATA_DIR=$TEST_DIR/data
DATASETS="GLOVE1M DEEP10M"
# The Faiss-graph variants too, which the default config does not run.
METHODS="\$METHODS PiP-faiss Ada-Ef-faiss ANNiE-simple-faiss ANNiE-quantile-faiss"
for METHOD in \$METHODS; do LEARNING_QUERIES[\$METHOD]=128; done
TUNING_QUERIES=128
VALIDATION_QUERIES=16
TESTING_QUERIES=16
METHOD_SETTINGS[ADAEF_NUM_BINS]=7
METHOD_SETTINGS[LIRA_EPOCHS]=3
METHOD_SETTINGS[LAET_ROUNDS]=3
METHOD_SETTINGS[PCE_EPOCHS]=3
K_VALUES="10 100 250 500"
TARGET_RECALLS="0.8 0.99 1"
# A tuning-only target, prepared but not evaluated; the evaluated targets are tuned too.
TUNING_TARGET_RECALLS="0.5 0.8"
HNSW_M=16
HNSW_EF_CONSTRUCTION=100
HNSW_EF_SEARCH=500
IVF_NLIST=16
IVF_NPROBE=16
INDEX_DIR=$TEST_DIR/index
WORK_DIR=$TEST_DIR/work
RESULTS_DIR=$TEST_DIR/results
BUILD_JOBS=4
EOF_CONFIG
# The runners run under NUMA_POLICY (numactl --interleave=all, experiments/endor.conf) where
# numactl works; elsewhere (not installed, or not permitted, as in a Docker container without
# --cap-add SYS_NICE) directly, as the suite checks results, not timings.
if ! numactl --interleave=all true > /dev/null 2>&1; then
    echo 'NUMA_POLICY=""' >> "$TEST_DIR/config.sh"
fi
# GLOVE1M's runner options, as experiments/run_endor.sh passes them (with 128 learning queries),
# for the unit tests.
source "$TEST_DIR/config.sh"
DATASET=GLOVE1M
source experiments/runner_options.sh
RUNNER_OPTIONS+=(--learning_queries 128)

# Step 3: the C++ unit tests. Each is one file in scripts/tests/, compiled here without CMake.
COMPILE="c++ -std=c++17 -O2 -fopenmp"
$COMPILE scripts/tests/test_endor_measures.cpp -o "$TEST_DIR/test_measures"
"$TEST_DIR/test_measures"
$COMPILE scripts/tests/test_endor_options.cpp -o "$TEST_DIR/test_options"
"$TEST_DIR/test_options" "$TEST_DIR/data" "$TEST_DIR/options-check"
$COMPILE scripts/tests/test_endor_tuning.cpp -o "$TEST_DIR/test_tuning"
"$TEST_DIR/test_tuning" "$TEST_DIR/data" "$TEST_DIR/tuning-check"
$COMPILE scripts/tests/test_endor_preparation.cpp -o "$TEST_DIR/test_preparation"
"$TEST_DIR/test_preparation" "$TEST_DIR/data" "$TEST_DIR/preparation-check"
$COMPILE scripts/tests/test_endor_outputs.cpp -o "$TEST_DIR/test_outputs"
"$TEST_DIR/test_outputs" "$TEST_DIR/data" "$TEST_DIR/output-check"
OPENBLAS_NUM_THREADS=1 python3 scripts/tests/test_endor_outputs.py "$TEST_DIR/data" "$TEST_DIR/output-check"
# Compiled as the runners are (GNU C++, -O3 -march=native), where fused multiply-adds could show.
c++ -std=gnu++17 -O3 -march=native -fopenmp scripts/tests/test_endor_numpy.cpp -o "$TEST_DIR/test_numpy"
"$TEST_DIR/test_numpy"
# This one also prepopulates the fixture HNSW, with reversed internal-node order. Both
# Ada-Ef and ANNiE must preserve its external row labels throughout preparation and
# search, so it has to run before the methods do.
# ANNiE's hnswlib includes Boost's headers, from the system or a DEPENDENCY_PREFIXES folder.
INCLUDES=()
for FOLDER in ${DEPENDENCY_PREFIXES//;/ }; do
    INCLUDES+=(-I "$FOLDER/include")
done
$COMPILE -I src/methods/Ada-Ef -I src/methods/ANNiE/src "${INCLUDES[@]}" scripts/tests/test_hnsw_id_mapping.cpp -o "$TEST_DIR/test_mapping"
"$TEST_DIR/test_mapping" "${RUNNER_OPTIONS[@]}"

# Step 4: every method, cold. The validator rescores each result against the vectors and ground truth.
bash experiments/run_endor.sh "$TEST_DIR/config.sh"
OPENBLAS_NUM_THREADS=1 python3 scripts/tests/validate_endor_results.py "$TEST_DIR/data" "$TEST_DIR/results" --summary "$TEST_DIR/summary.csv"
# Again with the same work/index directories: only indexes may carry over from the previous sweep.
cat > "$TEST_DIR/repeat.sh" <<EOF_CONFIG
source $TEST_DIR/config.sh
RESULTS_DIR=$TEST_DIR/repeat-results
EOF_CONFIG
bash experiments/run_endor.sh "$TEST_DIR/repeat.sh"
OPENBLAS_NUM_THREADS=1 python3 scripts/tests/validate_endor_results.py "$TEST_DIR/data" "$TEST_DIR/repeat-results"
python3 scripts/tests/check_endor_preparation.py "$TEST_DIR/repeat-results" --previous "$TEST_DIR/results" --methods "$METHODS"
python3 scripts/tests/check_endor_tuning.py "$TEST_DIR/repeat-results" --methods "$METHODS"
python3 scripts/tests/check_endor_tuning.py "$TEST_DIR/results" --methods "$METHODS"

# Step 5: a tight effort ceiling must be honored and reported as unreachable, rather
# than silently increased to manufacture target recall. scripts/tests/check_endor_ceilings.py
# expects exactly these methods and ceilings.
cat > "$TEST_DIR/capped.sh" <<EOF_CONFIG
source $TEST_DIR/config.sh
METHODS="REM-HNSW REM-IVF PiP LAET-IVF LAET-HNSW Auncel PCE-IVFPQ QBAT-IVF PatienceEE-IVF SPANN-IVF"
K_VALUES=10
TARGET_RECALLS=1
HNSW_EF_SEARCH=10
IVF_NPROBE=1
METHOD_SETTINGS[LAET_MAX_DISTS]=10
RESULTS_DIR=$TEST_DIR/capped-results
EOF_CONFIG
bash experiments/run_endor.sh "$TEST_DIR/capped.sh"
OPENBLAS_NUM_THREADS=1 python3 scripts/tests/validate_endor_results.py "$TEST_DIR/data" "$TEST_DIR/capped-results"
python3 scripts/tests/check_endor_ceilings.py "$TEST_DIR/capped-results"

echo "Integration artifacts: $TEST_DIR"
