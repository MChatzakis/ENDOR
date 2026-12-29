#pragma once
// The shared Faiss HNSW graph of REM-HNSW, LAET-HNSW and DARTH+ on HNSW, by the dataset's metric
// (inner product or L2). It shares construction parameters, not edges, with the hnswlib graph of
// endor_hnsw.hpp.
//
// load_faiss_hnsw_index has the file built on first use, by the index builder
// (src/endor/index_builder/, with the shared Faiss), then loads it and checks every stored
// vector against the base file. DARTH+ loads the same file with its own copy of these
// checks (src/methods/DARTH/endor_darth_common.hpp): this header needs a newer Faiss than its fork.
#include "endor_ivf.hpp"
#include <faiss/IndexFlat.h>
#include <faiss/IndexHNSW.h>
#include <faiss/impl/DistanceComputer.h>
#include <faiss/index_io.h>
#include <faiss/utils/utils.h>

namespace endor
{
    using ENDORFaissHnswIndex = std::unique_ptr<faiss::IndexHNSWFlat>;
    // The shared Faiss HNSW graph (IndexHNSWFlat), built once by the index builder.
    inline ENDORLoadedIndex<ENDORFaissHnswIndex> load_faiss_hnsw_index(const ENDOROptions &options, const ENDORDataLoader::MappedBase &base)
    {
        ENDORLoadedIndex<ENDORFaissHnswIndex> loaded;
        loaded.path = fs::path(options.index_dir) / "faiss-hnsw" / options.dataset / ("M" + to_text(options.M) + "_efC" + to_text(options.ef_construction) + "_" + metric_tag(options.metric) + ".index");
        bool existed = build_index_once(loaded.path, [&](const fs::path &temporary) { return run_index_builder({"faiss-hnsw", options.data_dir, options.dataset, to_text(options.M), to_text(options.ef_construction)}, options.index_threads, temporary); });
        // Loading and validating it, with its peak memory.
        ENDORPeakMemory load_memory;
        auto load_start = ENDORClock::now();
        std::unique_ptr<faiss::Index> read(faiss::read_index(loaded.path.c_str()));
        auto *graph = dynamic_cast<faiss::IndexHNSWFlat *>(read.get());
        require(graph && graph->d == base.dimension && graph->ntotal == base.count && graph->is_trained && graph->metric_type == faiss_metric(options.metric) && graph->hnsw.nb_neighbors(0) == 2 * options.M && graph->hnsw.nb_neighbors(1) == options.M && graph->hnsw.efConstruction == options.ef_construction, "Shared Faiss HNSW configuration mismatch");
        // Faiss assigns implicit row IDs; verify the full storage in file order.
        auto *storage = dynamic_cast<faiss::IndexFlat *>(graph->storage);
        require(storage && storage->ntotal == base.count && storage->metric_type == graph->metric_type, "Expected uncompressed HNSW storage");
        for (int row = 0; row < base.count; ++row)
            require(!memcmp(storage->get_xb() + size_t(row) * base.dimension, base[row], base.dimension * sizeof(float)), "Faiss HNSW ID/vector mismatch");
        // Faiss's defaults, set explicitly: ordinary HNSW search.
        graph->hnsw.search_bounded_queue = true;
        graph->hnsw.check_relative_distance = true;
        require(graph->hnsw.search_method == faiss::HNSW::SM_DEFAULT, "Expected ordinary HNSW search");
        read.release();
        loaded.index = ENDORFaissHnswIndex(graph);
        loaded.steps = index_steps(loaded.path, existed, seconds_since(load_start), load_memory.stop());
        loaded.identity = file_hash(loaded.path);
        return loaded;
    }

} // namespace endor
