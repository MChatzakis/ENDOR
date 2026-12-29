// PiP (Patience in Proximity) on the shared hnswlib graph. A search stops once a `saturation`
// share of the top-k has stayed unchanged for `patience` expanded nodes, within its efSearch.
//
// The steps: for every k, a sweep of efSearch, patience and saturation on tuning queries
// (tuning.csv, written to this run's work directory), which freezes one setting per tuning target
// (tuned_targets.csv) and searches validation and testing queries with those of the evaluated
// targets. PiP fits no model. This file is a good template for a new runner on this graph.
//
// Run: bash experiments/run_endor.sh experiments/endor.conf PiP
#include "../../endor/endor_hnsw.hpp"
#include "../../endor/endor_tuning.hpp"
#include <climits>

// One candidate of the tuning grid.
struct Setting
{
    int ef_search;
    int patience;
    double saturation;
};

int main(int argc, char **argv)
{
    endor::ENDOROptions options(argc, argv);
    ENDORDataLoader loader(options.data_dir, options.dataset, options.metric);
    auto base = loader.map_base_vectors();
    endor::ENDORScorer scorer(base, options.metric == "inner-product", options.build_threads);
    endor::ENDORCountingSpace space(base->dimension, options.metric, scorer.max_norm2, false);
    auto graph = endor::load_hnswlib_index(options, *base, space);
    endor::ENDORQueries tuning(options, "tuning", options.tuning_queries, base->dimension);
    auto evaluation = endor::evaluation_queries(options, base->dimension);
    for (int k : options.k_values)
    {
        // An explicit grid (PIP_* in experiments/endor.conf): every efSearch of PIP_EF_SEARCH, raised
        // to k and at most the shared HNSW_EF_SEARCH, with every patience and saturation, and
        // ordinary HNSW (patience disabled) at that efSearch.
        std::set<int> ef_values;
        for (int ef : options.setting_list<int>("PIP_EF_SEARCH"))
            ef_values.insert(std::min(std::max(k, ef), options.ef_search));
        std::vector<Setting> settings;
        std::vector<std::string> labels;
        for (int ef : ef_values)
        {
            for (int patience : options.setting_list<int>("PIP_PATIENCE"))
                for (double saturation : options.setting_list<double>("PIP_SATURATION"))
                    settings.push_back({ef, patience, saturation});
            settings.push_back({ef, INT_MAX, 1.0});
        }
        for (auto setting : settings)
            labels.push_back("ef=" + endor::to_text(setting.ef_search) + ";patience=" + endor::to_text(setting.patience) + ";saturation=" + endor::to_text(setting.saturation));
        // The graph's efSearch is shared by every search thread: set it before a candidate's (or an
        // evaluation's) searches start, never during them.
        auto search = [&](const float *query, const Setting &setting)
        {
            endor::ENDORCountingSpace::reset();
            // Disabled patience is ordinary HNSW. Avoid repeatedly copying its
            // entire ef-sized heap merely to update an unused patience counter.
            if (setting.patience == INT_MAX)
                return endor::ENDORResult{endor::heap_ids(graph.index->searchKnn(query, k)), endor::ENDORCountingSpace::count, {}};
            auto found = graph.index->searchKnnWithPatienceInProximity(query, k, setting.saturation, setting.patience);
            return endor::ENDORResult{endor::heap_ids(found), endor::ENDORCountingSpace::count, {}};
        };

        // 1. Tune: measure every setting on the tuning queries (PiP fits nothing), and choose one
        // per tuning target.
        endor::ENDORPreparation tuning_stage(options, "PiP", "k" + endor::to_text(k));
        tuning_stage.steps = graph.steps;
        auto trials = endor::tune_grid(tuning_stage, tuning, k, labels, [&](int i, size_t candidate) { return search(tuning.query(i), settings[candidate]); }, options.search_threads,
                                       [&](size_t candidate) { graph.index->setEf(settings[candidate].ef_search); });
        auto chosen = endor::select_targets(tuning_stage, trials, labels, options.tuning_target_recalls);

        for (double target : options.target_recalls)
        {
            auto setting = settings[chosen.at(target).candidate];

            // 2. Evaluate it on the validation and testing queries.
            graph.index->setEf(setting.ef_search);
            endor::ENDORResultInfo info{"PiP", k, target, graph.identity, tuning_stage.steps, {}, endor::tuned_setting({{"ef_search", setting.ef_search}, {"patience", setting.patience}, {"saturation", setting.saturation}}, chosen.at(target), target)};
            for (auto &queries : evaluation)
                endor::evaluate(options, info, queries, scorer, [&](const float *query) { return search(query, setting); });
        }
    }
    return 0;
}
