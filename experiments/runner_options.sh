# The command line of every Endor runner and correctness check, as the array RUNNER_OPTIONS,
# built from the experiment config and the dataset being run, $DATASET. The learning-query
# count differs per method, so it is not here: experiments/run_endor.sh adds it.
#
# Not run directly: experiments/run_endor.sh and scripts/tests/run_endor_integration.sh source this
# file after the config, so the list is written in one place.
#
# Every runner takes every option and ignores those it does not use. All of them are
# required: ENDOROptions in src/endor/endor_runner.hpp rejects a missing or unknown option,
# and there are no defaults there.
#
# To add a method's setting: add it to METHOD_SETTINGS in experiments/endor.conf; it is
# passed below as --setting NAME=value. To add another option: add it to the config, pass
# it here, and read it in ENDOROptions (src/endor/endor_runner.hpp); scripts/tests/test_helpers.hpp
# lists those too.
RUNNER_OPTIONS=(
    --data_dir "$DATA_DIR" --dataset "$DATASET" --testing_workloads "$TESTING_WORKLOADS"
    --num_experiments "$NUM_EXPERIMENTS"
    --k "$K_VALUES" --target_recalls "$TARGET_RECALLS" --tuning_target_recalls "$TUNING_TARGET_RECALLS"
    --tuning_queries "$TUNING_QUERIES"
    --validation_queries "$VALIDATION_QUERIES" --testing_queries "$TESTING_QUERIES"
    --M "$HNSW_M" --ef_construction "$HNSW_EF_CONSTRUCTION" --ef_search "$HNSW_EF_SEARCH"
    --nlist "$IVF_NLIST" --nprobe "$IVF_NPROBE" --index_dir "$INDEX_DIR"
    --work_dir "$WORK_DIR" --results_dir "$RESULTS_DIR" --build_threads "$BUILD_JOBS"
    --index_threads "$INDEX_THREADS" --search_threads "$SEARCH_THREADS"
)
for NAME in "${!METHOD_SETTINGS[@]}"; do
    RUNNER_OPTIONS+=(--setting "$NAME=${METHOD_SETTINGS[$NAME]}")
done
