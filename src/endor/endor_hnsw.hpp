#pragma once
// The shared hnswlib HNSW graph of Ada-Ef, ANNiE and PiP, so that they search the same edges:
//   - ENDORCountingSpace: the distance function of the dataset's metric, counting every call for
//     the result files;
//   - load_hnswlib_index: has the graph file built once (by the index builder), then loads and
//     validates it;
//   - heap_ids: turns hnswlib's result heap into a list of IDs.
// Each method compiles this header against its own hnswlib copy. A search then reads:
//
//     ENDORCountingSpace::reset();
//     auto found = graph.index->searchKnn(query, k);
//     return ENDORResult{heap_ids(found), ENDORCountingSpace::count, {}};
#include "endor_runner.hpp"
#include "hnswlib/hnswlib.h"
namespace endor
{
    // The distance of the shared graph's metric, hnswlib's squared L2 or 1 - q.x, counting every
    // call: one counter per search thread, so every query-vector evaluation is counted, including
    // upper-layer descent and the base-layer entry evaluation.
    class ENDORCountingSpace : public hnswlib::SpaceInterface<float>
    {
        std::unique_ptr<hnswlib::SpaceInterface<float>> raw_;
        struct Param
        {
            size_t dimension;
            hnswlib::DISTFUNC<float> fn;
            void *raw;
            double max_norm2;
            bool lift;
        };
        Param param_;
        static float distance(const void *a, const void *b, const void *data)
        {
            auto &p = *static_cast<const Param *>(data);
            ++count;
            float raw = p.fn(a, b, p.raw);
            if (!p.lift)
                return raw;
            // ANNiE needs nonnegative distance features. On inner product, this squared-distance
            // lift preserves raw inner-product ranking for a fixed query.
            // The query's squared norm is computed once, at its first distance call.
            if (a != last_query)
            {
                last_query = a;
                query_norm2 = 0;
                auto q = static_cast<const float *>(a);
                for (size_t j = 0; j < p.dimension; ++j)
                    query_norm2 += double(q[j]) * q[j];
            }
            // hnswlib's raw distance is 1 - q.x, so this is ||q||^2 + M^2 - 2 q.x.
            return std::max(0.0, query_norm2 + p.max_norm2 + 2 * (double(raw) - 1));
        }
        static hnswlib::SpaceInterface<float> *raw_space(size_t dim, const std::string &metric)
        {
            if (metric == "inner-product")
                return new hnswlib::InnerProductSpace(dim);
            return new hnswlib::L2Space(dim);
        }

    public:
        static inline thread_local uint64_t count = 0;
        static inline thread_local const void *last_query = nullptr;
        static inline thread_local double query_norm2 = 0;
        // `metric`: the dataset's (ENDOROptions::metric). `norm2`: the largest squared base norm.
        // `lift`: ANNiE sets it, for inner product only (squared L2 is already nonnegative); Ada-Ef
        // and PiP use raw distances.
        ENDORCountingSpace(size_t dim, const std::string &metric, double norm2, bool lift) : raw_(raw_space(dim, metric)), param_{dim, raw_->get_dist_func(), raw_->get_dist_func_param(), norm2, lift && metric == "inner-product"} {}
        size_t get_data_size() override { return raw_->get_data_size(); }
        hnswlib::DISTFUNC<float> get_dist_func() override { return distance; }
        void *get_dist_func_param() override { return &param_; }
        static void reset()
        {
            count = 0;
            last_query = nullptr;
        }
    };
    using ENDORHnswGraph = std::shared_ptr<hnswlib::HierarchicalNSW<float>>;
    // The shared hnswlib HNSW graph, built once by the index builder (src/endor/index_builder/, with
    // PiP's hnswlib), and loaded with `space` so its distance calls are counted.
    inline ENDORLoadedIndex<ENDORHnswGraph> load_hnswlib_index(const ENDOROptions &options, const ENDORDataLoader::MappedBase &base, ENDORCountingSpace &space)
    {
        ENDORLoadedIndex<ENDORHnswGraph> loaded;
        // M, efConstruction and the metric are in the file name: changing them builds another graph.
        loaded.path = fs::path(options.index_dir) / "hnswlib-hnsw" / options.dataset / ("M" + to_text(options.M) + "_efC" + to_text(options.ef_construction) + "_" + metric_tag(options.metric) + ".index");
        bool existed = build_index_once(loaded.path, [&](const fs::path &temporary) { return run_index_builder({"hnswlib-hnsw", options.data_dir, options.dataset, to_text(options.M), to_text(options.ef_construction)}, options.index_threads, temporary); });
        // Loading and validating it, with its peak memory.
        ENDORPeakMemory load_memory;
        auto load_start = ENDORClock::now();
        auto graph = std::make_shared<hnswlib::HierarchicalNSW<float>>(&space, loaded.path.string(), false, base.count);
        require(graph->cur_element_count == size_t(base.count) && graph->M_ == size_t(options.M) && graph->ef_construction_ == size_t(options.ef_construction), "Shared HNSW configuration mismatch");
        // Internal graph order can differ from dataset order. Only external labels
        // identify base rows, including when a compatible graph was imported.
        std::vector<bool> seen(base.count, false);
        for (int node = 0; node < base.count; ++node)
        {
            auto row = graph->getExternalLabel(node);
            require(row < size_t(base.count) && !seen[row], "HNSW labels must map bijectively to base rows");
            seen[row] = true;
            require(!memcmp(graph->getDataByInternalId(node), base[row], base.dimension * sizeof(float)), "HNSW vectors differ from base");
        }
        loaded.index = graph;
        loaded.steps = index_steps(loaded.path, existed, seconds_since(load_start), load_memory.stop());
        loaded.identity = file_hash(loaded.path);
        return loaded;
    }
    template <class Heap>
    std::vector<int64_t> heap_ids(Heap heap)
    {
        // hnswlib returns the worst result first; emit nearest-first external IDs.
        std::vector<int64_t> ids(heap.size());
        for (size_t i = ids.size(); i-- > 0; heap.pop())
            ids[i] = heap.top().second;
        return ids;
    }
} // namespace endor
