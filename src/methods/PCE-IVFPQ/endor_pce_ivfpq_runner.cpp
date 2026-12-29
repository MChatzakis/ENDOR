// PCE-IVFPQ on the shared IVF index. The model and its search are in endor_pce.hpp.
//
// The steps, rebuilt in a fresh work directory except the search:
//   1. fit: training.bin and model, PCE-Net trained once on the learning queries for every k
//      (k is one of its inputs), in endor_pce.hpp;
//   2. tune: tuning.csv, for every k, a sweep of the scaling factor on tuning queries, which
//      picks one per tuning target (tuned_targets.csv);
//   3. evaluate: search of validation and testing queries with the factor of each evaluated target.
//
// Run: bash experiments/run_endor.sh experiments/endor.conf PCE-IVFPQ
#include "endor_pce.hpp"
#include <optional>

#ifndef _OPENMP
#error "PCE-IVFPQ fitting and tuning require the runner to compile with OpenMP enabled"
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

    // 1. Fit PCE-Net, once for every k, on learning queries loaded for this step only.
    double max_norm2 = endor::ivf_lift_norm2(*ivf.index, scorer.max_norm2);
    pce::Fitted fitted;
    {
        endor::ENDORQueries learning(options, "learning", options.learning_queries, base->dimension);
        fitted = pce::fit_model(options, ivf, learning, max_norm2);
    }
    pce::Net net(fitted.model);
    endor::require(net.d == base->dimension, "PCE-Net dimension mismatch");
    pce::Engine engine(*ivf.index, net, max_norm2, options.nprobe);

    // The tuning grid: the authors' sweep of the scaling factor, from PCE_FACTOR_FIRST to
    // PCE_FACTOR_LAST in steps of PCE_FACTOR_STEP (experiments/endor.conf), the smaller factors of
    // PCE_LOW_FACTORS, which bring a prediction down to a single list for the lowest targets, and
    // the cap, whose full scan reaches every target.
    double first = options.setting_real("PCE_FACTOR_FIRST"), step = options.setting_real("PCE_FACTOR_STEP"), last = options.setting_real("PCE_FACTOR_LAST");
    endor::require(first > 0 && step > 0 && last >= first, "Invalid PCE_FACTOR_* settings");
    std::set<double> factor_values{double(options.nprobe)};
    for (double factor : options.setting_list<double>("PCE_LOW_FACTORS"))
    {
        endor::require(factor > 0, "PCE_LOW_FACTORS must be positive");
        factor_values.insert(factor);
    }
    for (long i = 0; i <= std::lround((last - first) / step); ++i)
        factor_values.insert(endor::parse_real(endor::to_text(first + i * step)));
    std::vector<double> factors(factor_values.begin(), factor_values.end());
    std::vector<std::string> labels;
    for (double factor : factors)
        labels.push_back("scaling_factor=" + endor::to_text(factor));

    for (int k : options.k_values)
    {
        // 2. Tune: measure every factor on the tuning queries, at the current nprobe ceiling.
        endor::ENDORPreparation tuning_stage(options, "PCE-IVFPQ", "k" + endor::to_text(k) + "/tuning");
        tuning_stage.steps = fitted.steps;
        std::vector<endor::ENDORTuningTrial> trials;
        {
            // Factors increase: compute each prediction and scan prefix once per query/k, and
            // release them before evaluating.
            std::vector<pce::Engine::TuningQuery> prepared(tuning.count);
            trials = endor::tune_grid(tuning_stage, tuning, k, labels, [&](int i, size_t candidate) -> endor::ENDORResult { return engine.tune(prepared[i], tuning.query(i), k, factors[candidate]); }, options.search_threads);
        }
        // ... and choose one per tuning target.
        auto chosen = endor::select_targets(tuning_stage, trials, labels, options.tuning_target_recalls);

        for (double target : options.target_recalls)
        {
            double factor = factors[chosen.at(target).candidate];

            // 3. Evaluate it on the validation and testing queries.
            endor::ENDORResultInfo info{"PCE-IVFPQ", k, target, ivf.identity, tuning_stage.steps, {"lists_scanned", "predicted_nprobe"}, endor::tuned_setting({{"scaling_factor", factor}}, chosen.at(target), target)};
            for (auto &queries : evaluation)
                endor::evaluate(options, info, queries, scorer, [&](const float *query) { return engine.search(query, k, factor); });
        }
    }
    return 0;
}
