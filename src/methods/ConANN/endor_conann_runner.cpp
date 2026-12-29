// ConANN on the shared IVF index, with ConANN's own Faiss fork. The steps, with the
// fitting and tuning in endor_conann.hpp:
//   1. for every k, the score tables of the learning and tuning queries;
//   2. for every tuning target, one conformal threshold tuned from those tables;
//   3. search of validation and testing queries at the threshold of each evaluated target. A
//      threshold above 1 means the risk bound is unattainable, and the search scans every list
//      instead. Every result also lists the tuning-only targets' thresholds (endor::merge_steps).
//
// Run: bash experiments/run_endor.sh experiments/endor.conf ConANN
#include "endor_conann.hpp"
#include "../../endor/endor_tuning.hpp"

int main(int argc, char **argv)
{
    endor::ENDOROptions options(argc, argv);
    ENDORDataLoader loader(options.data_dir, options.dataset, options.metric);

    auto base = loader.map_base_vectors();
    endor::ENDORScorer scorer(base, options.metric == "inner-product", options.build_threads);
    auto ivf = endor::load_ivf_index(options, *base);

    conann::set_score_scale(*ivf.index, *base, scorer.max_norm2);
    endor::ENDORQueries tuning(options, "tuning", options.tuning_queries, base->dimension);

    auto evaluation = endor::evaluation_queries(options, base->dimension);

    for (int k : options.k_values)
    {
        // Each tuning target's tuned parameters and preparation steps.
        std::map<double, conann::IVF::CalibrationResults> tuned;
        std::map<double, std::vector<endor::ENDORPreparationStep>> tuned_steps;
        {
            // 1. The score tables of the learning and tuning queries, which no target changes.
            endor::ENDORQueries learning(options, "learning", options.learning_queries, base->dimension);
            auto tables = conann::compute_score_tables(options, *ivf.index, learning, tuning, k, ivf.steps);
            auto table_steps = tables.steps;
            for (double target : options.tuning_target_recalls)
            {
                // 2. Tune each target's threshold on those tables.
                tables.steps = table_steps;
                tuned[target] = conann::tune_threshold(options, *ivf.index, tables, target);
                tuned_steps[target] = tables.steps;
            }
            // The tables and the learning queries are no longer needed.
            conann::release_score_tables(*ivf.index);
        }
        std::vector<std::vector<endor::ENDORPreparationStep>> tuning_only;
        for (double target : options.tuning_only_targets())
            tuning_only.push_back(tuned_steps.at(target));
        for (double target : options.target_recalls)
        {
            const auto &parameters = tuned.at(target);

            // 3. Evaluate it on the validation and testing queries.
            endor::ENDORResultInfo info{"ConANN", k, target, ivf.identity, endor::merge_steps(tuned_steps.at(target), tuning_only), {}, {{"lamhat", parameters.lamhat}, {"lambda_reg", parameters.regLambda}, {"full_scan_fallback", parameters.lamhat > 1}}};
            // One result buffer per search thread; faiss's distance counter is per thread too.
            std::vector<std::vector<float>> distances(options.search_threads, std::vector<float>(k));
            std::vector<std::vector<faiss::idx_t>> ids(options.search_threads, std::vector<faiss::idx_t>(k));

            for (auto &queries : evaluation)
                endor::evaluate(options, info, queries, scorer, [&](const float *query)
                {
                    auto &found_distances = distances[endor::search_thread()];
                    auto &found_ids = ids[endor::search_thread()];
                    faiss::indexIVF_stats.reset();
                    ivf.index->search_conann(1, query, found_distances.data(), found_ids.data(), parameters);
                    return endor::ENDORResult{{found_ids.begin(), found_ids.end()}, uint64_t(options.nlist + faiss::indexIVF_stats.ndis), {}};
                });
        }
    }
    return 0;
}
