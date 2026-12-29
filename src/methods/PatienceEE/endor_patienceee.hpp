#pragma once
// PatienceEE (early exit by patience, faiss_pEE: a faiss 1.7.4 fork) on the shared Faiss IVF, rule
// only: no LightGBM exit model. A search probes lists in order of their centroid distance, within
// the shared nprobe (IVF_NPROBE), and stops once at least a `tolerance` share of its top-k has
// stayed unchanged for `patience` consecutive probed lists. Patience 0 disables the rule: plain
// IVF at the full nprobe. That candidate is always in the tuning grid, so the grid's most accurate
// setting is the plain search.
//
// The steps: for every k, a sweep of patience x tolerance on the tuning queries (tuning.csv in
// this run's work directory), which freezes one setting per tuning target (tuned_targets.csv) and
// searches the validation and testing queries with those of the evaluated targets. PatienceEE fits nothing.
//
// Distance counts follow REM-IVF's (src/methods/REM/endor_rem_common.hpp): every coarse centroid
// (nlist) plus every scanned base vector. The counter, like the early exit's buffers, belongs to
// one search call (never the fork's process-wide indexIVF_stats), so SEARCH_THREADS queries may
// be searched at a time.
//
// The fork also has an HNSW early exit; the benchmark does not use it.
#include "../../endor/endor_ivf.hpp"
#include "../../endor/endor_tuning.hpp"

namespace pee
{
    inline const std::string method = "PatienceEE-IVF";

    // One candidate of the tuning grid; patience 0 disables early exit (tolerance is then 0 too).
    struct Setting
    {
        int patience;
        double tolerance;
    };

    // One PatienceEE search: IndexIVF::search for one query (rank the `nprobe` nearest lists,
    // then scan them in order, stopping early by patience), with this call's own statistics.
    // Rule-only early exit after list 0 (exit_index 0) needs a previous and a first top-k buffer and
    // one stable-step counter.
    inline endor::ENDORResult search(const faiss::IndexIVFFlat &ivf, const float *query, int k, int nprobe, const Setting &setting)
    {
        std::vector<float> coarse_distances(nprobe);
        std::vector<faiss::idx_t> lists(nprobe);
        ivf.quantizer->search(1, query, nprobe, coarse_distances.data(), lists.data());
        std::vector<float> distances(k);
        std::vector<faiss::idx_t> ids(k);
        faiss::SearchParametersIVF parameters;
        parameters.nprobe = nprobe;
        faiss::IndexIVFStats stats;
        if (setting.patience > 0)
        {
            parameters.patience = setting.patience;
            parameters.tolerance = float(setting.tolerance);
            parameters.exit_index = 0;
            std::vector<faiss::idx_t> previous(k), first(k), stable(1);
            parameters.previous_search_buffer = previous.data();
            parameters.first_search_buffer = first.data();
            parameters.stable_probes_buffer = stable.data();
            ivf.search_preassigned_with_early_stopping(1, query, k, lists.data(), coarse_distances.data(), distances.data(), ids.data(), false, &parameters, &stats, previous.data(), first.data(), stable.data());
        }
        else
        {
            ivf.search_preassigned(1, query, k, lists.data(), coarse_distances.data(), distances.data(), ids.data(), false, &parameters, &stats);
        }
        return endor::ENDORResult{{ids.begin(), ids.end()}, uint64_t(ivf.nlist + stats.ndis), {}};
    }

    // The tuning grid (PEE_* in experiments/endor.conf), then the disabled rule.
    inline std::vector<Setting> tuning_grid(const endor::ENDOROptions &options)
    {
        std::vector<Setting> settings;
        for (int patience : options.setting_list<int>("PEE_PATIENCE"))
        {
            endor::require(patience > 0, "PatienceEE patience values must be positive");
            for (double tolerance : options.setting_list<double>("PEE_TOLERANCE"))
            {
                endor::require(tolerance > 0 && tolerance <= 1, "PatienceEE tolerances must be in (0, 1]");
                settings.push_back({patience, tolerance});
            }
        }
        settings.push_back({0, 0});
        return settings;
    }

    // The whole run, called by the runner's main().
    inline int run(int argc, char **argv)
    {
        endor::ENDOROptions options(argc, argv);
        ENDORDataLoader loader(options.data_dir, options.dataset, options.metric);
        auto base = loader.map_base_vectors();
        endor::ENDORScorer scorer(base, options.metric == "inner-product", options.build_threads);
        auto ivf = endor::load_ivf_index(options, *base);
        endor::ENDORQueries tuning(options, "tuning", options.tuning_queries, base->dimension);
        auto evaluation = endor::evaluation_queries(options, base->dimension);
        auto settings = tuning_grid(options);
        int nprobe = options.nprobe;
        std::vector<std::string> labels;
        for (auto setting : settings)
            labels.push_back("nprobe=" + endor::to_text(nprobe) + ";patience=" + endor::to_text(setting.patience) + ";tolerance=" + endor::to_text(setting.tolerance));
        for (int k : options.k_values)
        {
            // 1. Tune: measure every setting on the tuning queries (PatienceEE fits nothing).
            endor::ENDORPreparation tuning_stage(options, method, "k" + endor::to_text(k));
            tuning_stage.steps = ivf.steps;
            auto trials = endor::tune_grid(tuning_stage, tuning, k, labels, [&](int i, size_t candidate) { return search(*ivf.index, tuning.query(i), k, nprobe, settings[candidate]); }, options.search_threads);
            // ... and choose one per tuning target.
            auto chosen = endor::select_targets(tuning_stage, trials, labels, options.tuning_target_recalls);

            for (double target : options.target_recalls)
            {
                auto setting = settings[chosen.at(target).candidate];

                // 2. Evaluate it on the validation and testing queries.
                endor::ENDORResultInfo info{method, k, target, ivf.identity, tuning_stage.steps, {}, endor::tuned_setting({{"nprobe", nprobe}, {"patience", setting.patience}, {"tolerance", setting.tolerance}}, chosen.at(target), target)};
                for (auto &queries : evaluation)
                    endor::evaluate(options, info, queries, scorer, [&](const float *query) { return search(*ivf.index, query, k, nprobe, setting); });
            }
        }
        return 0;
    }
} // namespace pee
