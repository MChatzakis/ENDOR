// LIRA keeps its learned redundant partitions. The steps, rebuilt in a fresh work directory except
// the search:
//   1. fit: for every k, the partitions (k-means on base vectors) and the probing model (trained
//      on the learning queries), in endor_lira.hpp;
//   2. tune: tuning.csv, a sweep of the probing threshold on tuning queries, which picks one per
//      tuning target (tuned_targets.csv);
//   3. evaluate: search of validation and testing queries at the threshold of each evaluated target.
//
// Run: bash experiments/run_endor.sh experiments/endor.conf LIRA
#include "endor_lira.hpp"

#ifndef _OPENMP
#error "LIRA tuning requires the runner to compile with OpenMP enabled"
#endif
int main(int argc, char **argv)
{
    endor::ENDOROptions options(argc, argv);
    ENDORDataLoader loader(options.data_dir, options.dataset, options.metric);
    auto base = loader.map_base_vectors();
    endor::ENDORScorer scorer(base, options.metric == "inner-product", options.build_threads);
    endor::ENDORQueries tuning(options, "tuning", options.tuning_queries, base->dimension);
    auto evaluation = endor::evaluation_queries(options, base->dimension);
    for (int k : options.k_values)
    {
        // 1. Fit the partitions and the probing model, on learning queries loaded for this step only.
        lira_endor::Fitted fitted;
        {
            endor::ENDORQueries learning(options, "learning", options.learning_queries, base->dimension);
            fitted = lira_endor::fit_partitions_and_model(options, loader, *base, k, learning);
        }
        const auto &model = *fitted.model;

        // 2. Tune: measure every threshold of the grid (LIRA_THRESHOLDS in experiments/endor.conf)
        // on the tuning queries. Higher thresholds probe fewer partitions. The negative endpoint
        // also includes probabilities that underflow to zero, giving a full scan.
        std::vector<double> thresholds = options.setting_list<double>("LIRA_THRESHOLDS");
        std::vector<std::string> labels;
        for (double threshold : thresholds)
            labels.push_back("threshold=" + endor::to_text(threshold));
        endor::ENDORPreparation tuning_stage(options, "LIRA", "k" + endor::to_text(k) + "/tuning");
        tuning_stage.steps = fitted.steps;
        auto trials = endor::tune_grid(tuning_stage, tuning, k, labels, [&](int i, size_t candidate) { return lira_endor::search(model, tuning.query(i), k, thresholds[candidate]); }, options.search_threads);
        // ... and choose one per tuning target.
        auto chosen = endor::select_targets(tuning_stage, trials, labels, options.tuning_target_recalls);

        for (double target : options.target_recalls)
        {
            double threshold = thresholds[chosen.at(target).candidate];

            // 3. Evaluate it on the validation and testing queries.
            endor::ENDORResultInfo info{"LIRA", k, target, fitted.identity, tuning_stage.steps, {"lists_scanned"}, endor::tuned_setting({{"threshold", threshold}}, chosen.at(target), target)};
            for (auto &queries : evaluation)
                endor::evaluate(options, info, queries, scorer, [&](const float *query) { return lira_endor::search(model, query, k, threshold); });
        }
    }
    return 0;
}
