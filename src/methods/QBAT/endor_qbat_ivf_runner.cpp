// QBAT on the shared IVF index. The model and its search are in endor_qbat.hpp.
//
// The steps, rebuilt in a fresh work directory except the search, for every k and tuning target:
//   1. fit: training_rows and model.txt, the budget model trained on the learning queries, in
//      endor_qbat.hpp;
//   2. tune: tuning.csv, a sweep of the budget factor on tuning queries, which picks the cheapest
//      one reaching the target;
//   3. evaluate (evaluated targets only): search of validation and testing queries with that
//      factor. Every result also lists the tuning-only targets' models and sweeps (endor::merge_steps).
//
// Run: bash experiments/run_endor.sh experiments/endor.conf QBAT-IVF
#include "endor_qbat.hpp"

#ifndef _OPENMP
#error "QBAT-IVF fitting and tuning require the runner to compile with OpenMP enabled"
#endif
int main(int argc, char **argv)
{
    endor::ENDOROptions options(argc, argv);
    ENDORDataLoader loader(options.data_dir, options.dataset, options.metric);
    auto base = loader.map_base_vectors();
    endor::ENDORScorer scorer(base, options.metric == "inner-product", options.build_threads);
    auto ivf = endor::load_ivf_index(options, *base);
    endor::ENDORQueries tuning(options, "tuning", options.tuning_queries, base->dimension);
    auto evaluation = endor::evaluation_queries(options, base->dimension);
    const double max_norm2 = endor::ivf_lift_norm2(*ivf.index, scorer.max_norm2);
    qbat::Engine engine(*ivf.index, max_norm2, options.nprobe);

    // The tuning grid: QBAT_FACTORS (experiments/endor.conf), plus the cap, whose full scan
    // reaches every target.
    auto factor_list = options.setting_list<double>("QBAT_FACTORS");
    std::set<double> factor_values(factor_list.begin(), factor_list.end());
    factor_values.insert(double(options.nprobe));
    endor::require(*factor_values.begin() > 0, "QBAT_FACTORS must be positive");
    std::vector<double> factors(factor_values.begin(), factor_values.end());
    std::vector<std::string> labels;
    for (double factor : factors)
        labels.push_back("budget_factor=" + endor::to_text(factor));

    for (int k : options.k_values)
    {
        // 1. Fit one model per tuning target, on learning queries loaded for this k only.
        std::map<double, qbat::Fitted> fitted;
        {
            endor::ENDORQueries learning(options, "learning", options.learning_queries, base->dimension);
            for (double target : options.tuning_target_recalls)
                fitted[target] = qbat::fit_model(options, ivf, learning, k, target, max_norm2);
        }
        struct Tuned
        {
            endor::ENDORTuningTrial chosen;
            std::vector<endor::ENDORPreparationStep> steps;
        };
        std::map<double, Tuned> tuned;
        for (double target : options.tuning_target_recalls)
        {
            const auto model = qbat::load(fitted.at(target));

            // 2. Tune: measure every factor on the tuning queries, at the current nprobe ceiling.
            endor::ENDORPreparation tuning_stage(options, "QBAT-IVF", "k" + endor::to_text(k) + "/target" + endor::to_text(target) + "/tuning");
            tuning_stage.steps = fitted.at(target).steps;
            std::vector<endor::ENDORTuningTrial> trials;
            {
                // Factors increase: compute each prediction and scan prefix once per query, and
                // release them before evaluating.
                std::vector<qbat::Engine::TuningQuery> prepared(tuning.count);
                trials = endor::tune_grid(tuning_stage, tuning, k, labels, [&](int i, size_t candidate) -> endor::ENDORResult { return engine.tune(prepared[i], model, tuning.query(i), k, factors[candidate]); }, options.search_threads);
            }
            // ... and choose the cheapest factor reaching the target.
            tuned[target] = {endor::select_trial(trials, target), tuning_stage.steps};
        }
        std::vector<std::vector<endor::ENDORPreparationStep>> tuning_only;
        for (double target : options.tuning_only_targets())
            tuning_only.push_back(tuned.at(target).steps);

        for (double target : options.target_recalls)
        {
            const auto model = qbat::load(fitted.at(target));
            const auto &chosen = tuned.at(target).chosen;
            double factor = factors[chosen.candidate];

            // 3. Evaluate it on the validation and testing queries.
            endor::ENDORResultInfo info{"QBAT-IVF", k, target, ivf.identity, endor::merge_steps(tuned.at(target).steps, tuning_only), {"lists_scanned", "predicted_budget"}, endor::tuned_setting({{"budget_factor", factor}}, chosen, target)};
            for (auto &queries : evaluation)
                endor::evaluate(options, info, queries, scorer, [&](const float *query) { return engine.search(model, query, k, factor); });
        }
    }
    return 0;
}
