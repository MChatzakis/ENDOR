// Builds every shared index of one dataset ahead of the runs: the Faiss IVF index, the Faiss HNSW
// graph and the hnswlib HNSW graph, by the dataset's metric, with the config's IVF_NLIST, HNSW_M
// and HNSW_EF_CONSTRUCTION. Without it, each runner builds the indexes it needs the first time;
// with it, runs only load them. It also adds the dataset's build times to
// INDEX_DIR/index_build_times.csv.
//
// It calls the runners' own loaders (load_ivf_index in src/endor/endor_ivf.hpp,
// load_faiss_hnsw_index in src/endor/endor_faiss_hnsw.hpp and load_hnswlib_index in
// src/endor/endor_hnsw.hpp), so it writes the same files, under the same names, built the same way,
// as the runners would: each loader has a missing index built by the index builder
// (endor_build_index.cpp), with INDEX_THREADS threads. An index that already exists is not
// rebuilt; every index is then loaded and checked against the base vectors, as a runner does. The
// indexes are built one after another, and each is freed before the next, so memory holds one
// index at a time.
//
// It takes a runner's command line (experiments/runner_options.sh) and uses only the dataset,
// index and thread options. Run it with experiments/create_all_indexes.sh, which builds it and
// runs it on every dataset in DATASETS.
#include "../endor_faiss_hnsw.hpp"
#include "../endor_hnsw.hpp"
#include "../endor_ivf.hpp"

// Prints one index's file, whether it was built now or already there, and its check time.
// `steps` are the loader's two preparation steps: the build, then the load and check. Returns
// the build step.
endor::ENDORPreparationStep report(const std::string &name, const std::vector<endor::ENDORPreparationStep> &steps)
{
    const auto &build = steps[0], &check = steps[1];
    std::cout << name << ": " << build.artifact;
    if (build.reused)
        std::cout << " (already built";
    else
        std::cout << " (built in " << build.seconds << " s";
    std::cout << ", loaded and checked in " << check.seconds << " s)" << std::endl;
    return build;
}

// Adds the dataset's row to INDEX_DIR/index_build_times.csv: its metric, the index settings, and
// each index's build time in seconds. That time is the one saved next to the index when it was
// built (build_index_once in src/endor/endor_runner.hpp), in this run or earlier: the index's
// construction alone (training and adding the vectors), not loading the vectors nor writing the
// file. It is "unknown" for an index built elsewhere.
void add_build_times(const endor::ENDOROptions &options, const std::vector<endor::ENDORPreparationStep> &builds)
{
    endor::fs::path path = endor::fs::path(options.index_dir) / "index_build_times.csv";
    bool new_file = !endor::fs::exists(path);
    std::ofstream out(path, std::ios::app);
    if (new_file)
        out << "dataset,metric,ivf_nlist,hnsw_m,hnsw_ef_construction,faiss_ivf_seconds,faiss_hnsw_seconds,hnswlib_hnsw_seconds\n";
    out << std::setprecision(17) << options.dataset << ',' << options.metric << ',' << options.nlist << ',' << options.M << ',' << options.ef_construction;
    for (const auto &build : builds)
    {
        out << ',';
        if (build.time_known)
            out << build.seconds;
        else
            out << "unknown";
    }
    out << '\n';
    endor::require(bool(out), "Cannot write " + path.string());
    std::cout << "Build times: " << path.string() << std::endl;
}

int main(int argc, char **argv)
{
    endor::ENDOROptions options(argc, argv);
    ENDORDataLoader loader(options.data_dir, options.dataset, options.metric);
    auto base = loader.map_base_vectors();

    // Each loader returns the loaded index, which is freed at the end of its line.
    std::vector<endor::ENDORPreparationStep> builds;
    builds.push_back(report("Faiss IVF", endor::load_ivf_index(options, *base).steps));
    builds.push_back(report("Faiss HNSW", endor::load_faiss_hnsw_index(options, *base).steps));
    // The hnswlib graph is loaded with a distance-counting space. Nothing is searched here, so
    // its settings (the largest base norm, and no lift) do not matter.
    endor::ENDORCountingSpace space(base->dimension, options.metric, 0, false);
    builds.push_back(report("hnswlib HNSW", endor::load_hnswlib_index(options, *base, space).steps));
    add_build_times(options, builds);
    return 0;
}
