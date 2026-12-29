#pragma once
// SPANN-IVF: SPANN's query-aware posting pruning on the shared Faiss IVF. SPANN (Chen et al.,
// NeurIPS 2021) ranks its heads by distance to the query and searches the posting of every head
// at most (1 + epsilon) times as far as the nearest one, up to a cap (SPTAG's
// SPANN::Index::SearchIndex, AnnService/src/Core/SPANN/SPANNIndex.cpp, at the commit in
// docs/method_repo_changes/SPANN.upstream.json). Here the heads are the shared IVF's centroids,
// ranked exactly by its flat coarse quantizer, the postings are its lists, and the cap is
// IVF_NPROBE: the rule chooses each query's nprobe. SPANN's own index (many small balanced
// postings, vectors replicated across them, a graph over the heads) is not used.
//
// The rule, on squared distances as SPTAG compares them:
//   - d_i is the squared distance from the query to the i-th nearest centroid: squared L2, or on
//     inner product |q|^2 + M^2 - 2 q.c, the squared L2 distance between q' = (q, 0) and
//     c' = (c, sqrt(M^2 - |c|^2)), M^2 the largest squared norm of a base vector or centroid. It
//     orders the centroids as inner product does and is nonnegative, which a ratio needs;
//   - lists are scanned nearest first while d_i <= (1 + epsilon)^2 d_1: epsilon bounds the
//     Euclidean distance, as the paper writes the rule, hence the square;
//   - SPTAG's guard: when that limit is 0 (a query on its nearest centroid), nothing is pruned;
//   - epsilon -1 disables the rule: every list up to IVF_NPROBE, plain IVF at the ceiling.
//
// For every k, a sweep of SPANN_EPSILONS (plus -1) on the tuning queries (tuning.csv in this
// run's work directory) freezes one epsilon per tuning target (tuned_targets.csv), and the
// validation and testing queries are searched with those of the evaluated targets.
// SPANN-IVF fits nothing. Work, as REM-IVF's: every centroid (nlist) and every scanned vector.
// A search keeps its state and statistics to itself and only reads the index, so SEARCH_THREADS
// queries may be searched at a time.
#include "../../endor/endor_ivf.hpp"
#include "../../endor/endor_tuning.hpp"

namespace spann_ivf
{
    inline const std::string method = "SPANN-IVF";

    // What a search needs besides the query and its setting.
    struct Context
    {
        const faiss::IndexIVFFlat *ivf;
        int nprobe;         // IVF_NPROBE: the most lists a query scans
        bool inner_product; // the IVF's metric
        double lift2;       // M^2: the largest squared norm of a base vector or centroid
    };
    inline Context make_context(const faiss::IndexIVFFlat &ivf, int nprobe, double max_base_norm2)
    {
        auto *centroids = dynamic_cast<const faiss::IndexFlat *>(ivf.quantizer);
        endor::require(centroids != nullptr, "Expected a flat coarse quantizer");
        Context context{&ivf, nprobe, ivf.metric_type == faiss::METRIC_INNER_PRODUCT, max_base_norm2};
        for (size_t list = 0; list < ivf.nlist; ++list)
        {
            const float *centroid = centroids->get_xb() + list * ivf.d;
            double norm2 = 0;
            for (int j = 0; j < ivf.d; ++j)
                norm2 += double(centroid[j]) * centroid[j];
            context.lift2 = std::max(context.lift2, norm2);
        }
        return context;
    }

    // d_i from the coarse search's value for that list: its squared L2 distance, or on inner
    // product its inner product with the query (|q|^2 is the query's squared norm).
    inline double squared_distance(const Context &context, double query_norm2, float coarse) { return context.inner_product ? query_norm2 + context.lift2 - 2.0 * coarse : coarse; }

    // How many of the query's nearest lists (`lists`, `coarse`: the coarse search's ranking of
    // context.nprobe lists) the rule scans at `epsilon`. The nearest list is always within the limit.
    inline int lists_to_scan(const Context &context, const float *query, const float *coarse, const faiss::idx_t *lists, double epsilon)
    {
        if (epsilon < 0)
            return context.nprobe;
        double query_norm2 = 0;
        if (context.inner_product)
            for (int j = 0; j < context.ivf->d; ++j)
                query_norm2 += double(query[j]) * query[j];
        double limit = squared_distance(context, query_norm2, coarse[0]) * (1 + epsilon) * (1 + epsilon);
        int scanned = 1;
        while (scanned < context.nprobe && lists[scanned] >= 0 && !(limit > 0 && squared_distance(context, query_norm2, coarse[scanned]) > limit))
            ++scanned;
        return scanned;
    }

    // One SPANN-IVF search: rank IVF_NPROBE lists by their centroids, keep the nearest ones the rule
    // allows, and scan them (IndexIVF::search_preassigned) with this call's own statistics.
    inline endor::ENDORResult search(const Context &context, const float *query, int k, double epsilon)
    {
        const auto &ivf = *context.ivf;
        std::vector<float> coarse(context.nprobe);
        std::vector<faiss::idx_t> lists(context.nprobe);
        ivf.quantizer->search(1, query, context.nprobe, coarse.data(), lists.data());
        int scanned = lists_to_scan(context, query, coarse.data(), lists.data(), epsilon);
        std::vector<float> distances(k);
        std::vector<faiss::idx_t> ids(k);
        faiss::SearchParametersIVF parameters;
        parameters.nprobe = scanned;
        faiss::IndexIVFStats stats;
        ivf.search_preassigned(1, query, k, lists.data(), coarse.data(), distances.data(), ids.data(), false, &parameters, &stats);
        return endor::ENDORResult{{ids.begin(), ids.end()}, uint64_t(ivf.nlist + stats.ndis), {double(scanned)}};
    }

    // The tuning grid (SPANN_EPSILONS in experiments/endor.conf), then the disabled rule.
    inline std::vector<double> tuning_grid(const endor::ENDOROptions &options)
    {
        std::vector<double> epsilons;
        for (double epsilon : options.setting_list<double>("SPANN_EPSILONS"))
        {
            endor::require(epsilon >= 0, "SPANN-IVF epsilons must be nonnegative");
            epsilons.push_back(epsilon);
        }
        epsilons.push_back(-1);
        return epsilons;
    }

    // The whole run, called by the runner's main().
    inline int run(int argc, char **argv)
    {
        endor::ENDOROptions options(argc, argv);
        ENDORDataLoader loader(options.data_dir, options.dataset, options.metric);
        auto base = loader.map_base_vectors();
        endor::ENDORScorer scorer(base, options.metric == "inner-product", options.build_threads);
        auto ivf = endor::load_ivf_index(options, *base);
        auto context = make_context(*ivf.index, options.nprobe, scorer.max_norm2);
        endor::ENDORQueries tuning(options, "tuning", options.tuning_queries, base->dimension);
        auto evaluation = endor::evaluation_queries(options, base->dimension);
        auto epsilons = tuning_grid(options);
        std::vector<std::string> labels;
        for (double epsilon : epsilons)
            labels.push_back("nprobe=" + endor::to_text(options.nprobe) + ";epsilon=" + endor::to_text(epsilon));
        for (int k : options.k_values)
        {
            // 1. Tune: measure every epsilon on the tuning queries (SPANN-IVF fits nothing).
            endor::ENDORPreparation tuning_stage(options, method, "k" + endor::to_text(k));
            tuning_stage.steps = ivf.steps;
            auto trials = endor::tune_grid(tuning_stage, tuning, k, labels, [&](int i, size_t candidate) { return search(context, tuning.query(i), k, epsilons[candidate]); }, options.search_threads);
            // ... and choose one per tuning target.
            auto chosen = endor::select_targets(tuning_stage, trials, labels, options.tuning_target_recalls);

            for (double target : options.target_recalls)
            {
                double epsilon = epsilons[chosen.at(target).candidate];

                // 2. Evaluate it on the validation and testing queries.
                endor::ENDORResultInfo info{method, k, target, ivf.identity, tuning_stage.steps, {"lists_scanned"}, endor::tuned_setting({{"nprobe", options.nprobe}, {"epsilon", epsilon}}, chosen.at(target), target)};
                for (auto &queries : evaluation)
                    endor::evaluate(options, info, queries, scorer, [&](const float *query) { return search(context, query, k, epsilon); });
            }
        }
        return 0;
    }
} // namespace spann_ivf
