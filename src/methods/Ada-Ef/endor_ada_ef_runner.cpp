// Ada-Ef on the shared hnswlib graph. Ada-Ef chooses efSearch per query: it scores a
// query from its first base-layer distances, and looks up the ef for that score in a table.
//
// The steps, rebuilt in a fresh work directory except the search:
//   distribution.bin: distance moments of the whole base, once per dataset, computed from the
//     mapped base without copying it (endor_ada_ef_moments.hpp);
//   1. fit: ef_table.bin, for every k and target, the score-to-ef table, fit on learning queries;
//   2. evaluate: adaptive search of validation and testing queries.
// Only learning queries fit the tables; Ada-Ef has no tuning step.
//
// Ada-Ef models inner-product (and cosine) distances only, so it runs on inner-product datasets
// only: on an L2 dataset the runner says so and writes nothing.
//
// Run: bash experiments/run_endor.sh experiments/endor.conf Ada-Ef
#include "../../endor/endor_hnsw.hpp"
#include "hnswlib/adaptive_ef.h"
#include "endor_ada_ef_moments.hpp"

int main(int argc, char **argv)
{
    endor::ENDOROptions options(argc, argv);
    if (options.metric != "inner-product")
    {
        std::cout << "Ada-Ef runs on inner-product datasets only; skipping " << options.dataset << " (L2)" << std::endl;
        return 0;
    }
    // Ada-Ef's settings (ADAEF_* in experiments/endor.conf), named as upstream's parameters
    // (hnswlib/adaptive_ef.h).
    const float quantile_step = float(options.setting_real("ADAEF_QUANTILE_STEP"));
    const int statics_length = options.setting_int("ADAEF_STATICS_LENGTH");
    const int num_bins = options.setting_int("ADAEF_NUM_BINS");
    ENDORDataLoader loader(options.data_dir, options.dataset, options.metric);
    auto base = loader.map_base_vectors();
    // Score results with the common MIPS lift, but let Ada-Ef observe the raw
    // hnswlib distance 1-q.x expected by its database distribution model.
    endor::ENDORScorer scorer(base, true, options.build_threads);
    endor::ENDORCountingSpace space(base->dimension, options.metric, scorer.max_norm2, false);
    auto graph = endor::load_hnswlib_index(options, *base, space);
    auto evaluation = endor::evaluation_queries(options, base->dimension);

    // Full-base distance moments, independent of k and target.
    endor::ENDORPreparation distribution(options, "Ada-Ef", "distribution");
    distribution.steps = graph.steps;
    auto moments = distribution.build("distribution.bin", [&](const endor::fs::path &path)
    {
        endor::ENDORPreparationThreads threads(options.build_threads);
        // Ada-Ef's estimator of 1-q.x with its full covariance, from the mapped base: the same
        // distribution.bin as Ada-Ef's own, without a copy of the base.
        ada_ef_endor::MappedDistanceEstimator estimator(*base);
        hnswdis::save_estimator_to_file(estimator, path.string());
    });
    auto estimator = hnswdis::load_estimator_from_file(moments.string());
    hnswdis::ApproximatedScoreCalculator calculator(estimator, quantile_step, hnswdis::ApproximatedScoreCalculator::WeightDecayType::Exponential, num_bins);

    auto unused_data = std::make_shared<hnswdis::MatrixXf>();
    for (int k : options.k_values)
        for (double target : options.target_recalls)
        {
            // 1. Fit the score-to-ef table on the learning queries, loaded for this step only.
            endor::ENDORPreparation fitting(options, "Ada-Ef", "k" + endor::to_text(k) + "/target" + endor::to_text(target));
            fitting.steps = distribution.steps;
            endor::fs::path table;
            {
                // The upstream table fitter takes the learning queries and ground truth as Eigen matrices.
                endor::ENDORQueries learning(options, "learning", options.learning_queries, base->dimension);
                auto learning_queries = std::make_shared<hnswdis::MatrixXf>(learning.count, learning.dimension);
                auto learning_groundtruth = std::make_shared<hnswdis::MatrixXi>(learning.count, learning.groundtruth_depth);
                for (int i = 0; i < learning.count; ++i)
                {
                    for (int j = 0; j < learning.dimension; ++j)
                        (*learning_queries)(i, j) = learning.query(i)[j];
                    for (int j = 0; j < learning.groundtruth_depth; ++j)
                        (*learning_groundtruth)(i, j) = learning.groundtruth_of(i)[j];
                }
                table = fitting.build("ef_table.bin", [&](const endor::fs::path &path)
                {
                    endor::ENDORPreparationThreads threads(options.build_threads);
                    // Table fitting respects the configured efSearch ceiling.
                    hnswdis::EfAdapter adapter(graph.index, unused_data, k, "ipd", target, quantile_step, statics_length, learning_queries, learning_groundtruth, estimator, options.ef_search, hnswdis::ApproximatedScoreCalculator::WeightDecayType::Exponential, num_bins);
                    adapter.serialize(path.string());
                });
            }
            hnswdis::EfAdapter adapter(table.string());
            hnswdis::Sketch sketch(adapter.get_ef_recall_estimators(), target);
            // The table's weighted-average ef is the graph's default efSearch, within k and the ceiling.
            graph.index->setEf(std::clamp(int(adapter.get_wae()), k, options.ef_search));

            // 2. Evaluate on the validation and testing queries.
            endor::ENDORResultInfo info{"Ada-Ef", k, target, graph.identity, fitting.steps, {"query_score"}};
            for (auto &queries : evaluation)
                endor::evaluate(options, info, queries, scorer, [&](const float *query)
                {
                    // Adaptive search includes the query's score estimation.
                    endor::ENDORCountingSpace::reset();
                    auto found = graph.index->adaptiveSearchKnn(query, k, statics_length, calculator, &sketch);
                    return endor::ENDORResult{endor::heap_ids(found.first), endor::ENDORCountingSpace::count, {double(found.second)}};
                });
        }
    return 0;
}
