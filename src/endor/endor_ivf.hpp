#pragma once
// The shared IVF index, by the dataset's metric (inner product or L2). One file supplies the same
// centroids, lists and IDs to ConANN,
// Quake, REM-IVF, LAET-IVF, Auncel, PCE-IVFPQ and DARTH+, despite their different Faiss copies,
// so differences between them come from their stopping rules.
//
// load_ivf_index has the file built on first use, by the index builder
// (src/endor/index_builder/, with the shared Faiss), then loads it and checks every stored vector
// and row ID against the base file. Each method compiles this header against the Faiss it uses.
#include "endor_runner.hpp"
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/index_io.h>
namespace endor
{
    // The Faiss metric of a dataset's metric (ENDOROptions::metric).
    inline faiss::MetricType faiss_metric(const std::string &metric) { return metric == "inner-product" ? faiss::METRIC_INNER_PRODUCT : faiss::METRIC_L2; }
    using ENDORIvfIndex = std::unique_ptr<faiss::IndexIVFFlat>;
    // The shared IVF index (IndexIVFFlat), built once by the index builder.
    inline ENDORLoadedIndex<ENDORIvfIndex> load_ivf_index(const ENDOROptions &options, const ENDORDataLoader::MappedBase &base)
    {
        ENDORLoadedIndex<ENDORIvfIndex> loaded;
        loaded.path = fs::path(options.index_dir) / "faiss-ivf" / options.dataset / ("nlist" + to_text(options.nlist) + "_" + metric_tag(options.metric) + ".index");
        bool existed = build_index_once(loaded.path, [&](const fs::path &temporary) { return run_index_builder({"faiss-ivf", options.data_dir, options.dataset, to_text(options.nlist)}, options.index_threads, temporary); });
        // Loading and validating it, with its peak memory.
        ENDORPeakMemory load_memory;
        auto load_start = ENDORClock::now();
        std::unique_ptr<faiss::Index> read(faiss::read_index(loaded.path.c_str()));
        auto *ivf = dynamic_cast<faiss::IndexIVFFlat *>(read.get());
        require(ivf && ivf->is_trained && ivf->d == base.dimension && ivf->ntotal == base.count && ivf->nlist == size_t(options.nlist) && ivf->metric_type == faiss_metric(options.metric), "Shared IVF configuration mismatch");
        require(dynamic_cast<faiss::IndexFlat *>(ivf->quantizer), "Expected flat coarse quantizer");
        // Matching shape is insufficient: verify every stored row ID and vector.
        std::vector<bool> seen(base.count, false);
        for (size_t list = 0; list < ivf->nlist; ++list)
        {
            faiss::InvertedLists::ScopedIds ids(ivf->invlists, list);
            faiss::InvertedLists::ScopedCodes codes(ivf->invlists, list);
            for (size_t j = 0; j < ivf->invlists->list_size(list); ++j)
            {
                auto row = ids[j];
                require(row >= 0 && row < base.count && !seen[row], "IVF IDs must map bijectively to base rows");
                seen[row] = true;
                require(!memcmp(codes.get() + j * ivf->code_size, base[row], base.dimension * sizeof(float)), "Shared IVF vectors differ from dataset");
            }
        }
        // The most lists a search may scan.
        ivf->nprobe = options.nprobe;
        read.release();
        loaded.index = ENDORIvfIndex(ivf);
        loaded.steps = index_steps(loaded.path, existed, seconds_since(load_start), load_memory.stop());
        loaded.identity = file_hash(loaded.path);
        return loaded;
    }
} // namespace endor
