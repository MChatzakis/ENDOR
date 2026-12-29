// Quake on the shared IVF index: convert it to Quake's own format without changing its
// partitions (endor_static_quake.hpp), then run Quake's native adaptive partition scanning
// (APS) at each target. Quake takes the target at search time, so no recall model is fit,
// nothing is tuned, and only validation and testing queries are used.
//
// Run: bash experiments/run_endor.sh experiments/endor.conf Quake
#include "endor_static_quake.hpp"
#include <geometry.h>
int main(int argc, char **argv)
{
    endor::ENDOROptions options(argc, argv);
    // Quake's common.h switches every OpenMP parallel region off at program start
    // (omp_set_max_active_levels(0)), since upstream Quake runs its own worker threads. Allow one
    // level again, so that evaluate() can search several queries at a time; regions nested in a
    // search still run on one thread, as for every runner (OMP_MAX_ACTIVE_LEVELS=1).
    omp_set_max_active_levels(1);
    torch::set_num_threads(1);
    torch::set_num_interop_threads(1);
    ENDORDataLoader loader(options.data_dir, options.dataset, options.metric);
    auto base = loader.map_base_vectors();
    endor::ENDORScorer scorer(base, options.metric == "inner-product", options.build_threads);
    auto ivf = endor::load_ivf_index(options, *base);
    // Converting and validating the partitions is preparation, outside search latency; it holds
    // both the IVF index and Quake's copy of its lists at its peak memory.
    endor::ENDORPeakMemory conversion_memory;
    auto start = endor::ENDORClock::now();
    StaticQuake quake(*ivf.index);
    // Quake's APS lifts inner products by the largest base norm; on L2 it uses distances as they are.
    quake.max_norm = std::sqrt(scorer.max_norm2);
    // On L2, APS fills a global lookup table for the data's dimension (incomplete_beta_lookup in
    // geometry.h) on its first recall estimate, without a lock. Fill it here, before searches run
    // in parallel; it holds the same values whichever thread fills it, and inner-product
    // searches never read it.
    incomplete_beta_lookup(0.5, base->dimension);
    auto steps = ivf.steps;
    steps.push_back({"partition_conversion", ivf.path.string(), endor::seconds_since(start), false});
    steps.back().memusage = conversion_memory.stop();
    ivf.index.reset();
    auto evaluation = endor::evaluation_queries(options, base->dimension);
    // Targets are runtime APS inputs, so nothing is fit or tuned.
    for (int k : options.k_values)
        for (double target : options.target_recalls)
        {
            endor::ENDORResultInfo info{"Quake", k, target, ivf.identity, steps, {"lists_scanned"}};
            for (auto &queries : evaluation)
                endor::evaluate(options, info, queries, scorer, [&](const float *query)
                {
                    auto tensor = torch::from_blob(const_cast<float *>(query), {1, base->dimension}, torch::kFloat32);
                    auto found = quake.search(tensor, k, options.nprobe, target);
                    // Reported work also includes every coarse-centroid comparison.
                    return endor::ENDORResult{found.ids, uint64_t(options.nlist + found.distances), {double(found.lists.size())}};
                });
        }
    quake.assert_static();
    return 0;
}
