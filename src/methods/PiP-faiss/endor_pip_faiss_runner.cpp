// PiP-faiss: PiP (Patience in Proximity) inside Faiss's own HNSW search, on the shared Faiss graph
// (endor_pip_faiss.hpp), for comparing PiP across the two HNSW backends. Everything else is PiP's
// runner (../PiP/endor_pip_runner.cpp): for every k, a sweep of efSearch, saturation and patience on
// tuning queries (tuning.csv), with plain Faiss HNSW search (patience disabled) at each efSearch in
// the grid, which freezes one setting per tuning target (tuned_targets.csv) and searches validation
// and testing queries with those of the evaluated targets. With patience disabled it is REM-HNSW's
// search at that efSearch.
//
// Run: bash experiments/run_endor.sh experiments/endor.conf PiP-faiss
#include "endor_pip_faiss.hpp"
#include "../../endor/endor_tuning.hpp"

// One candidate of the tuning grid: its efSearch and PiP's setting.
struct Candidate
{
    int ef_search;
    pip_faiss::Setting setting;
};

int main(int argc, char **argv)
{
    endor::ENDOROptions options(argc, argv);
    ENDORDataLoader loader(options.data_dir, options.dataset, options.metric);
    auto base = loader.map_base_vectors();
    endor::ENDORScorer scorer(base, options.metric == "inner-product", options.build_threads);
    auto graph = endor::load_faiss_hnsw_index(options, *base);
    endor::ENDORQueries tuning(options, "tuning", options.tuning_queries, base->dimension);
    auto evaluation = endor::evaluation_queries(options, base->dimension);
    for (int k : options.k_values)
    {
        // The grid of PiP's runner (PIP_* in experiments/endor.conf): every efSearch of
        // PIP_EF_SEARCH, raised to k and at most the shared HNSW_EF_SEARCH, with every patience and
        // saturation, and plain Faiss HNSW (patience disabled) at that efSearch.
        std::set<int> ef_values;
        for (int ef : options.setting_list<int>("PIP_EF_SEARCH"))
            ef_values.insert(std::min(std::max(k, ef), options.ef_search));
        std::vector<Candidate> candidates;
        std::vector<std::string> labels;
        for (int ef : ef_values)
        {
            for (int patience : options.setting_list<int>("PIP_PATIENCE"))
                for (double saturation : options.setting_list<double>("PIP_SATURATION"))
                    candidates.push_back({ef, {patience, saturation}});
            candidates.push_back({ef, {INT_MAX, 1.0}});
        }
        for (const auto &candidate : candidates)
            labels.push_back("ef=" + endor::to_text(candidate.ef_search) + ";patience=" + endor::to_text(candidate.setting.patience) + ";saturation=" + endor::to_text(candidate.setting.saturation));
        auto search = [&](const float *query, const Candidate &candidate) { return pip_faiss::search(*graph.index, query, k, candidate.ef_search, candidate.setting); };

        // 1. Tune: measure every setting on the tuning queries (PiP fits nothing), and choose one
        // per tuning target.
        endor::ENDORPreparation tuning_stage(options, "PiP-faiss", "k" + endor::to_text(k));
        tuning_stage.steps = graph.steps;
        auto trials = endor::tune_grid(tuning_stage, tuning, k, labels, [&](int i, size_t candidate) { return search(tuning.query(i), candidates[candidate]); }, options.search_threads);
        auto chosen = endor::select_targets(tuning_stage, trials, labels, options.tuning_target_recalls);

        for (double target : options.target_recalls)
        {
            const auto &candidate = candidates[chosen.at(target).candidate];

            // 2. Evaluate it on the validation and testing queries.
            endor::ENDORResultInfo info{"PiP-faiss", k, target, graph.identity, tuning_stage.steps, {}, endor::tuned_setting({{"ef_search", candidate.ef_search}, {"patience", candidate.setting.patience}, {"saturation", candidate.setting.saturation}}, chosen.at(target), target)};
            for (auto &queries : evaluation)
                endor::evaluate(options, info, queries, scorer, [&](const float *query) { return search(query, candidate); });
        }
    }
    return 0;
}
