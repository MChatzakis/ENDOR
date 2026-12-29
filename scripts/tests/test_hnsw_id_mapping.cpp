// Compiled against Ada-Ef's own hnswlib. A valid persisted graph is free to
// number its internal nodes differently from the base-vector row labels.
#include "../../src/endor/endor_hnsw.hpp"
int main(int argc, char **argv)
{
    endor::ENDOROptions options(argc, argv);
    ENDORDataLoader loader(options.data_dir, options.dataset, options.metric);
    auto base = loader.map_base_vectors();
    // Pre-build the shared graph with the rows inserted in reverse order.
    auto path = endor::fs::path(options.index_dir) / "hnswlib-hnsw" / options.dataset / ("M" + endor::to_text(options.M) + "_efC" + endor::to_text(options.ef_construction) + "_" + endor::metric_tag(options.metric) + ".index");
    endor::require(!endor::fs::exists(path), "This fixture requires an empty HNSW index directory");
    endor::fs::create_directories(path.parent_path());
    // The dataset's metric; the counting does not matter here.
    endor::ENDORCountingSpace raw(base->dimension, options.metric, 0, false);
    hnswlib::HierarchicalNSW<float> built(&raw, base->count, options.M, options.ef_construction, 100);
    for (int row = base->count - 1; row >= 0; --row)
        built.addPoint((*base)[row], row);
    built.saveIndex(path.string());

    endor::ENDORCountingSpace space(base->dimension, options.metric, 0, false);
    auto graph = endor::load_hnswlib_index(options, *base, space);
    endor::require(graph.index->getExternalLabel(0) == size_t(base->count - 1), "Fixture did not permute nodes");
    endor::ENDORQueries queries(options, "testing", 4, base->dimension);
    graph.index->setEf(base->count);
    endor::ENDORScorer scorer(base, options.metric == "inner-product");
    for (int i = 0; i < queries.count; ++i)
    {
        auto found = endor::heap_ids(graph.index->searchKnn(queries.query(i), 10));
        endor::require(scorer(queries.query(i), queries.groundtruth_of(i), 10, found).recall == 1, "External labels failed exact-search check");
    }
    std::cout << "Permuted HNSW internal-node mapping verified\n";
    return 0;
}
