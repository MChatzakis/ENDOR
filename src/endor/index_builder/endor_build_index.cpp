// The index builder: builds one shared index of a dataset, and writes it to a file: the Faiss IVF
// index, the Faiss HNSW graph or the hnswlib HNSW graph, by the dataset's metric (inner product or
// L2, from ENDORDataLoader's table).
//
// Runners never build these indexes themselves. When one is missing, the runner's loader
// (load_ivf_index in src/endor/endor_ivf.hpp, load_faiss_hnsw_index in
// src/endor/endor_faiss_hnsw.hpp, load_hnswlib_index in src/endor/endor_hnsw.hpp, or DARTH's
// load_hnsw_index) runs this program, and so does endor_create_all_indexes.cpp, through the same
// loaders, to build every index ahead. The runners link different Faiss copies (1.8 to 1.15) and
// hnswlib copies, which could build different indexes from the same settings. This program links
// the shared Faiss (src/commons/faiss) and uses PiP's hnswlib (stock hnswlib 0.8.0, made safe for
// parallel inserts), so an index is built the same way whichever method needs it first.
//
// experiments/build_endor.sh builds it into $BUILD_DIR/index_builder/. Every runner has that path
// compiled in, as ENDOR_INDEX_BUILDER (src/endor/endor_build.cmake).
//
// Usage:
//   endor_build_index faiss-ivf    DATA_DIR DATASET NLIST THREADS OUTPUT
//   endor_build_index faiss-hnsw   DATA_DIR DATASET M EF_CONSTRUCTION THREADS OUTPUT
//   endor_build_index hnswlib-hnsw DATA_DIR DATASET M EF_CONSTRUCTION THREADS OUTPUT
// It writes the index to OUTPUT and, to OUTPUT.build_seconds, the seconds the index itself took to
// build: training and adding the vectors, not loading them nor writing the file. THREADS is the
// OpenMP thread count (INDEX_THREADS); runners start this program with run_index_builder
// (src/endor/endor_runner.hpp), which gives BLAS as many. The builds are parallel, so an index
// can differ slightly between builds; the benchmark builds each index with the same settings and
// INDEX_THREADS.
#include "../endor_ivf.hpp"
#include "hnswlib/hnswlib.h"
#include <faiss/IndexFlat.h>
#include <faiss/IndexHNSW.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/index_io.h>
#include <faiss/utils/random.h>

int main(int argc, char **argv)
{
    std::vector<std::string> args(argv + 1, argv + argc);
    endor::require((args.size() == 6 && args[0] == "faiss-ivf") || (args.size() == 7 && (args[0] == "faiss-hnsw" || args[0] == "hnswlib-hnsw")), "Usage: endor_build_index faiss-ivf DATA_DIR DATASET NLIST THREADS OUTPUT\n       endor_build_index faiss-hnsw DATA_DIR DATASET M EF_CONSTRUCTION THREADS OUTPUT\n       endor_build_index hnswlib-hnsw DATA_DIR DATASET M EF_CONSTRUCTION THREADS OUTPUT");
    const std::string &kind = args[0], &data_dir = args[1], &dataset = args[2], &output = args.back();
    int threads = endor::parse_int(args[args.size() - 2]);

    // The base vectors, in file order: each vector's ID in the index is its row.
    const std::string metric = ENDORDataLoader::dataset_metric(dataset);
    const bool inner_product = metric == "inner-product";
    ENDORDataLoader loader(data_dir, dataset, metric);
    auto vectors = loader.load_base_vectors();
    endor::ENDORPreparationThreads preparation(threads);
    double build_seconds;

    if (kind == "faiss-ivf")
    {
        // The shared IVF index: IndexIVFFlat with NLIST lists.
        int nlist = endor::parse_int(args[3]);
        faiss::IndexIVFFlat index(new faiss::IndexFlat(vectors.dimension, endor::faiss_metric(metric)), vectors.dimension, nlist, endor::faiss_metric(metric));
        index.own_fields = true;
        // Faiss's k-means defaults, written out. Only nlist and the metric are in the file name,
        // so delete the index files after changing these.
        index.cp.seed = 1234;
        index.cp.niter = 25;
        index.cp.nredo = 1;
        index.cp.min_points_per_centroid = 39;
        index.cp.max_points_per_centroid = 256;
        // On inner product, spherical clustering normalizes the centroids (the stored base vectors
        // stay raw); L2 uses plain k-means.
        index.cp.spherical = inner_product;
        auto start = endor::ENDORClock::now();
        index.train(vectors.count, vectors.values.data());
        index.add(vectors.count, vectors.values.data());
        build_seconds = endor::seconds_since(start);
        faiss::write_index(&index, output.c_str());
    }
    else if (kind == "faiss-hnsw")
    {
        // The shared Faiss HNSW graph: IndexHNSWFlat with M neighbours per node.
        int M = endor::parse_int(args[3]), ef_construction = endor::parse_int(args[4]);
        faiss::IndexHNSWFlat graph(vectors.dimension, M, endor::faiss_metric(metric));
        graph.hnsw.efConstruction = ef_construction;
        // M and efConstruction are in the file name; the seed is not, so delete the index files
        // after changing it.
        graph.hnsw.rng = faiss::RandomGenerator(12345);
        graph.verbose = true;
        // IDs are assigned in file order. The shared Faiss builds the links with its
        // level-bucketed parallel builder.
        auto start = endor::ENDORClock::now();
        graph.add(vectors.count, vectors.values.data());
        build_seconds = endor::seconds_since(start);
        faiss::write_index(&graph, output.c_str());
    }
    else
    {
        // The shared hnswlib HNSW graph, with M neighbours per node: hnswlib's 1 - q.x or squared L2.
        int M = endor::parse_int(args[3]), ef_construction = endor::parse_int(args[4]);
        std::unique_ptr<hnswlib::SpaceInterface<float>> space;
        if (inner_product)
            space = std::make_unique<hnswlib::InnerProductSpace>(vectors.dimension);
        else
            space = std::make_unique<hnswlib::L2Space>(vectors.dimension);
        auto row = [&](int i) { return vectors.values.data() + size_t(i) * vectors.dimension; };
        auto start = endor::ENDORClock::now();
        // 100 is hnswlib's default random seed.
        hnswlib::HierarchicalNSW<float> graph(space.get(), vectors.count, M, ef_construction, 100);
        // Each vector is labelled with its row. The first is inserted alone, as the entry point
        // (as hnswlib's Python bindings do), and the others in parallel.
        graph.addPoint(row(0), 0);
#pragma omp parallel for schedule(dynamic, 256)
        for (int i = 1; i < vectors.count; ++i)
            graph.addPoint(row(i), i);
        build_seconds = endor::seconds_since(start);
        graph.saveIndex(output);
    }
    std::ofstream(output + ".build_seconds") << std::setprecision(17) << build_seconds << '\n';
    return 0;
}
