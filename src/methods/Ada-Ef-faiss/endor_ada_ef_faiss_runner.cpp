// Ada-Ef-faiss: Ada-Ef inside Faiss's own HNSW search, on the shared Faiss graph
// (endor_ada_ef_faiss.hpp), for comparing Ada-Ef across the two HNSW backends. The steps are those
// of Ada-Ef's runner (../Ada-Ef/endor_ada_ef_runner.cpp), rebuilt in a fresh work directory except the search:
//   distribution.bin: distance moments of the whole base, once per dataset, computed from the
//     mapped base without copying it (../Ada-Ef/endor_ada_ef_moments.hpp);
//   1. fit: ef_table.bin, for every k and target, the score-to-ef table, fit on learning queries
//      with Faiss searches;
//   2. evaluate: adaptive search of validation and testing queries inside Faiss's search.
// As Ada-Ef, it runs on inner-product datasets only.
//
// Run: bash experiments/run_endor.sh experiments/endor.conf Ada-Ef-faiss
#include "endor_ada_ef_faiss.hpp"
#include "../Ada-Ef/endor_ada_ef_moments.hpp"

int main(int argc, char **argv)
{
    endor::ENDOROptions options(argc, argv);
    if (options.metric != "inner-product")
    {
        std::cout << "Ada-Ef-faiss runs on inner-product datasets only; skipping " << options.dataset << " (L2)" << std::endl;
        return 0;
    }
    // Ada-Ef's settings (ADAEF_* in experiments/endor.conf).
    const float quantile_step = float(options.setting_real("ADAEF_QUANTILE_STEP"));
    const int statics_length = options.setting_int("ADAEF_STATICS_LENGTH");
    const int num_bins = options.setting_int("ADAEF_NUM_BINS");
    ENDORDataLoader loader(options.data_dir, options.dataset, options.metric);
    auto base = loader.map_base_vectors();
    endor::ENDORScorer scorer(base, true, options.build_threads);
    auto graph = endor::load_faiss_hnsw_index(options, *base);
    auto evaluation = endor::evaluation_queries(options, base->dimension);

    // Full-base distance moments, independent of k and target, as Ada-Ef's runner computes them.
    endor::ENDORPreparation distribution(options, "Ada-Ef-faiss", "distribution");
    distribution.steps = graph.steps;
    auto moments = distribution.build("distribution.bin", [&](const endor::fs::path &path)
    {
        endor::ENDORPreparationThreads threads(options.build_threads);
        ada_ef_endor::MappedDistanceEstimator estimator(*base);
        hnswdis::save_estimator_to_file(estimator, path.string());
    });
    auto estimator = hnswdis::load_estimator_from_file(moments.string());
    ada_ef_faiss::Calculator calculator(estimator, quantile_step, ada_ef_faiss::Calculator::WeightDecayType::Exponential, num_bins);

    for (int k : options.k_values)
        for (double target : options.target_recalls)
        {
            // 1. Fit the score-to-ef table on the learning queries, loaded for this step only.
            endor::ENDORPreparation fitting(options, "Ada-Ef-faiss", "k" + endor::to_text(k) + "/target" + endor::to_text(target));
            fitting.steps = distribution.steps;
            endor::fs::path table;
            {
                endor::ENDORQueries learning(options, "learning", options.learning_queries, base->dimension);
                table = fitting.build("ef_table.bin", [&](const endor::fs::path &path)
                {
                    endor::ENDORPreparationThreads threads(options.build_threads);
                    // Table fitting respects the configured efSearch ceiling.
                    ada_ef_faiss::fit_table(*graph.index, learning, k, float(target), calculator, size_t(statics_length), options.ef_search, path);
                });
            }
            hnswdis::EfAdapter adapter(table.string());
            hnswdis::Sketch sketch(adapter.get_ef_recall_estimators(), float(target));
            // The table's weighted-average ef is the default efSearch, within k and the ceiling.
            const int floor = std::clamp(int(adapter.get_wae()), k, options.ef_search);

            // 2. Evaluate on the validation and testing queries.
            endor::ENDORResultInfo info{"Ada-Ef-faiss", k, target, graph.identity, fitting.steps, {"query_score"}};
            for (auto &queries : evaluation)
                endor::evaluate(options, info, queries, scorer, [&](const float *query)
                {
                    // Adaptive search includes the query's score estimation.
                    return ada_ef_faiss::adaptive_search(*graph.index, query, k, size_t(statics_length), calculator, &sketch, floor);
                });
        }
    return 0;
}
