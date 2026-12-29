#pragma once
// REM maps each recall target to a fixed search effort, from the mean recall of its tuning
// queries (its only preparation data; REM uses no learning queries). Validation and testing use
// that effort unchanged; there is no per-query recall estimator or early exit.
//
// REM is the benchmark's baseline: what a method must beat without any stopping rule. tune_efforts()
// finds, per k and tuning target (TUNING_TARGET_RECALLS with the evaluated targets), the smallest
// effort (efSearch or nprobe) whose mean tuning recall meets the target, by binary search, written as
// recall_effort.txt in this run's work directory; the evaluated targets (TARGET_RECALLS) are searched
// with theirs. The result column tuning_recall, common to every method that chooses a setting,
// holds that mean.
#include "../../endor/endor_ivf.hpp"
#include "../../endor/endor_faiss_hnsw.hpp"
namespace rem
{
    enum class Variant
    {
        hnsw,
        ivf
    };

    inline std::string method_name(Variant variant) { return variant == Variant::hnsw ? "REM-HNSW" : "REM-IVF"; }

    struct Mapping
    {
        // achievable describes the learning mean at the configured effort ceiling,
        // not a per-query guarantee or a claim about testing recall.
        int effort;
        double recall;
        bool achievable;
    };
    // One plain Faiss search at a fixed effort: efSearch for HNSW, nprobe for IVF.
    // Tuning and evaluation call the same native search path and counters.
    struct Searcher
    {
        const endor::ENDOROptions &options;
        faiss::IndexHNSWFlat *hnsw;
        faiss::IndexIVFFlat *ivf;
        int minimum(int k) const { return hnsw ? k : 1; }
        int maximum() const { return hnsw ? options.ef_search : options.nprobe; }
        endor::ENDORResult operator()(const float *query, int k, int effort) const
        {
            std::vector<float> distances(k);
            std::vector<faiss::idx_t> ids(k);
            faiss::SearchParametersHNSW hnsw_parameters;
            hnsw_parameters.efSearch = effort;
            hnsw_parameters.bounded_queue = true;
            hnsw_parameters.check_relative_distance = true;
            faiss::SearchParametersIVF ivf_parameters;
            ivf_parameters.nprobe = effort;
            faiss::hnsw_stats.reset();
            faiss::indexIVF_stats.reset();
            if (hnsw)
                hnsw->search(1, query, k, distances.data(), ids.data(), &hnsw_parameters);
            else
                ivf->search(1, query, k, distances.data(), ids.data(), &ivf_parameters);
            // This pinned Faiss HNSW counter omits its initial entry-point call.
            uint64_t count = hnsw ? faiss::hnsw_stats.ndis + 1 : options.nlist + faiss::indexIVF_stats.ndis;
            return endor::ENDORResult{{ids.begin(), ids.end()}, count, {}};
        }
    };
    // Mean recall of `queries` at one effort, remembering every effort already measured. The
    // queries are searched SEARCH_THREADS at a time; their recalls are added in query order, so the
    // mean does not depend on the thread count.
    inline double mean_recall(const Searcher &search, const endor::ENDORQueries &queries, int k, int effort, std::map<int, double> &measured)
    {
        if (measured.count(effort))
            return measured[effort];
        std::vector<double> recalls(queries.count);
        endor::for_each_query(queries.count, search.options.search_threads, [&](int i) { recalls[i] = endor::recall(queries.groundtruth_of(i), k, search(queries.query(i), k, effort).ids); });
        double total = 0;
        for (double value : recalls)
            total += value;
        return measured[effort] = total / queries.count;
    }
    // For each tuning target, the smallest effort whose mean recall of `queries` meets it.
    // Binary search assumes mean recall grows with effort. If the ceiling misses
    // the target, keep the ceiling and flag that.
    inline std::map<double, Mapping> tune_efforts(const endor::ENDOROptions &options, const Searcher &search, const endor::ENDORQueries &queries, int k, endor::ENDORPreparation &stage)
    {
        std::map<int, double> measured;
        std::map<double, Mapping> mappings;
        // One shared artifact owns every probe used by this requested target set,
        // so reused probes are neither omitted nor charged twice.
        stage.build("recall_effort.txt", [&](const endor::fs::path &path)
        {
            std::ofstream out(path);
            out << std::setprecision(17);
            for (double target : options.tuning_target_recalls)
            {
                Mapping mapping{search.maximum(), mean_recall(search, queries, k, search.maximum(), measured), false};
                mapping.achievable = mapping.recall + 1e-12 >= target;
                if (mapping.achievable)
                {
                    int low = search.minimum(k), high = search.maximum();
                    while (low < high)
                    {
                        int middle = low + (high - low) / 2;
                        if (mean_recall(search, queries, k, middle, measured) + 1e-12 >= target)
                            high = middle;
                        else
                            low = middle + 1;
                    }
                    mapping.effort = low;
                    mapping.recall = mean_recall(search, queries, k, low, measured);
                }
                mappings[target] = mapping;
                out << target << ' ' << mapping.effort << ' ' << mapping.recall << ' ' << mapping.achievable << '\n';
            }
            endor::require(bool(out), "Mapping write failed");
        });
        return mappings;
    }
    // The searched index: the shared Faiss HNSW graph or the shared IVF index.
    struct Indexes
    {
        endor::ENDORLoadedIndex<endor::ENDORFaissHnswIndex> hnsw;
        endor::ENDORLoadedIndex<endor::ENDORIvfIndex> ivf;
        std::string identity;
        std::vector<endor::ENDORPreparationStep> steps;
    };

    inline Indexes load_index(const endor::ENDOROptions &options, const ENDORDataLoader::MappedBase &base, Variant variant)
    {
        Indexes indexes;
        if (variant == Variant::hnsw)
        {
            indexes.hnsw = endor::load_faiss_hnsw_index(options, base);
            indexes.identity = indexes.hnsw.identity;
            indexes.steps = indexes.hnsw.steps;
        }
        else
        {
            indexes.ivf = endor::load_ivf_index(options, base);
            indexes.identity = indexes.ivf.identity;
            indexes.steps = indexes.ivf.steps;
        }
        // Faiss's HNSW distance counter needs its stats on (the default); searches read it.
        faiss::set_search_stats_enabled(true);
        return indexes;
    }

    // One variant's whole run, called by its runner's main().
    inline int run(int argc, char **argv, Variant variant)
    {
        endor::ENDOROptions options(argc, argv);
        ENDORDataLoader loader(options.data_dir, options.dataset, options.metric);
        auto base = loader.map_base_vectors();
        endor::ENDORScorer scorer(base, options.metric == "inner-product", options.build_threads);
        auto indexes = load_index(options, *base, variant);
        Searcher search{options, indexes.hnsw.index.get(), indexes.ivf.index.get()};
        endor::ENDORQueries tuning(options, "tuning", options.tuning_queries, base->dimension);
        auto evaluation = endor::evaluation_queries(options, base->dimension);
        std::string effort_column = variant == Variant::hnsw ? "ef_search" : "nprobe";
        for (int k : options.k_values)
        {
            // 1. Tune one effort per tuning target on the tuning queries (REM fits nothing).
            endor::ENDORPreparation tuning_stage(options, method_name(variant), "k" + endor::to_text(k));
            tuning_stage.steps = indexes.steps;
            auto mappings = tune_efforts(options, search, tuning, k, tuning_stage);
            for (double target : options.target_recalls)
            {
                const auto &mapping = mappings.at(target);
                // 2. Evaluate it on the validation and testing queries. Keep achieved recall and
                // reachability visible alongside the requested target, even when the effort ceiling
                // was insufficient.
                endor::ENDORResultInfo info{method_name(variant), k, target, indexes.identity, tuning_stage.steps, {}, {{effort_column, mapping.effort}, {"tuning_recall", mapping.recall}, {"target_reachable", mapping.achievable}}};
                for (auto &queries : evaluation)
                    endor::evaluate(options, info, queries, scorer, [&](const float *query) { return search(query, k, mapping.effort); });
            }
        }
        return 0;
    }
} // namespace rem
