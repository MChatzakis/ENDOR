#pragma once
// Adapt a shared Faiss IVF to native Quake APS while freezing its partitions.
// No maintenance, background workers, alternate stopping modes or retraining: Quake is a
// dynamic index, but the benchmark compares stopping rules on one fixed set of partitions.
#include "../../endor/endor_ivf.hpp"
#include <quake_index.h>
inline double elapsed_ms(endor::ENDORClock::time_point a, endor::ENDORClock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }
struct QueryResult
{
    // distances counts base-vector scans; the runner adds coarse comparisons.
    vector<int64_t> ids, lists;
    int64_t distances = 0;
    double coarse_ms = 0, scan_ms = 0;
};

// The shared IVF as a two-level Quake index: a flat parent holding the centroids, over
// the lists as its partitions.
class StaticQuake
{
public:
    shared_ptr<QuakeIndex> index;
    vector<int64_t> list_sizes;
    vector<float> centroids;
    int dimension;
    int64_t ntotal;
    faiss::MetricType metric;
    double max_norm = 0;

    // Convert the index, and check that lists, IDs and vectors came through unchanged.
    explicit StaticQuake(const faiss::IndexIVFFlat &source)
    {
        endor::require((source.metric_type == faiss::METRIC_L2 || source.metric_type == faiss::METRIC_INNER_PRODUCT) && source.is_trained, "Expected a trained L2 IndexIVFFlat");
        endor::require(source.nlist > 1 && source.ntotal > 0 && source.d > 0, "Invalid IVF index");
        auto *lists = dynamic_cast<faiss::ArrayInvertedLists *>(source.invlists);
        endor::require(lists != nullptr, "Expected ArrayInvertedLists in the shared IVF index");
        endor::require(lists->code_size == size_t(source.d) * sizeof(float), "Expected uncompressed float32 lists");
        metric = source.metric_type;
        dimension = source.d;
        ntotal = source.ntotal;
        centroids.resize(source.nlist * dimension);
        source.quantizer->reconstruct_n(0, source.nlist, centroids.data());

        // Native Quake flat parent over the ORIGINAL centroids, preserving IDs.
        auto parent_store = std::make_shared<faiss::DynamicInvertedLists>(1, dimension * sizeof(float));
        vector<int64_t> centroid_ids(source.nlist);
        std::iota(centroid_ids.begin(), centroid_ids.end(), 0);
        parent_store->add_entries(0, source.nlist, centroid_ids.data(), reinterpret_cast<const uint8_t *>(centroids.data()));
        auto parent = make_index(nullptr, parent_store, 1);

        // Upstream conversion copies each list without training or reassigning.
        auto store = std::shared_ptr<faiss::DynamicInvertedLists>(faiss::convert_from_array_invlists(lists));
        index = make_index(parent, store, 0);
        endor::require(index->ntotal() == source.ntotal && index->nlist() == int64_t(source.nlist), "Quake conversion changed ntotal/nlist");
        for (size_t p = 0; p < source.nlist; ++p)
        {
            const auto count = lists->list_size(p);
            endor::require(store->list_size(p) == count, "Quake conversion changed a list size");
            if (count)
            {
                endor::require(std::memcmp(store->get_ids(p), lists->get_ids(p), count * sizeof(int64_t)) == 0, "Quake conversion changed vector IDs");
                endor::require(std::memcmp(store->get_codes(p), lists->get_codes(p), count * lists->code_size) == 0, "Quake conversion changed vectors");
            }
            list_sizes.push_back(count);
        }
        assert_static();
    }

    void assert_static() const
    {
        // Guard benchmark comparability before and after the complete sweep.
        endor::require(!index->maintenance_policy_ && !index->parent_->maintenance_policy_, "Maintenance must be absent");
        endor::require(!index->query_coordinator_->maintenance_policy_ && !index->parent_->query_coordinator_->maintenance_policy_, "Coordinator maintenance must be absent");
        endor::require(index->ntotal() == ntotal && index->nlist() == int64_t(list_sizes.size()), "Index size changed during evaluation");
        const auto store = index->partition_manager_->partition_store_;
        for (size_t p = 0; p < list_sizes.size(); ++p)
            endor::require(store->list_size(p) == size_t(list_sizes[p]), "Partition size changed during evaluation");
        const auto parent = index->parent_->partition_manager_->partition_store_;
        endor::require(parent->list_size(0) == list_sizes.size(), "Centroid count changed");
        endor::require(std::memcmp(parent->get_codes(0), centroids.data(), centroids.size() * sizeof(float)) == 0, "Centroids changed during evaluation");
    }

    // One query. Its candidates are the nprobe nearest lists (IVF_NPROBE, every IVF method's
    // ceiling), and APS decides how many of them to scan. Upstream instead considers
    // initial_search_fraction of the lists (0.1, so 102 of 1024) when a target is set; that is
    // native QuakeIndex::search with initial_search_fraction = nprobe / nlist.
    QueryResult search(const Tensor &query, int k, int nprobe, float recall_target)
    {
        // First choose candidate centroids exhaustively; APS then decides how
        // many of those lists to visit. A negative target disables early exit.
        endor::require(nprobe > 0 && nprobe <= int(list_sizes.size()), "Invalid candidate-list budget");
        auto params = std::make_shared<SearchParams>();
        params->k = k;
        params->mips_max_norm = max_norm;
        params->nprobe = nprobe;
        params->recall_target = recall_target;
        params->num_threads = 1;
        params->batched_scan = false;
        params->track_hits = false;
        params->use_auncel = false;
        params->use_spann = false;
        // Keep coarse selection separate only to account for the visited list IDs and
        // their sizes without a second search.
        auto coarse_params = std::make_shared<SearchParams>();
        coarse_params->k = nprobe;
        coarse_params->recall_target = -1;
        coarse_params->num_threads = 1;
        coarse_params->track_hits = false;
        const auto start = endor::ENDORClock::now();
        auto candidates = index->parent_->search(query, coarse_params);
        const auto coarse_end = endor::ENDORClock::now();
        auto result = index->query_coordinator_->serial_scan(query, candidates->ids, params);
        const auto scan_end = endor::ENDORClock::now();

        QueryResult out;
        out.coarse_ms = elapsed_ms(start, coarse_end);
        out.scan_ms = elapsed_ms(coarse_end, scan_end);
        auto ids = result->ids.contiguous();
        out.ids.assign(ids.data_ptr<int64_t>(), ids.data_ptr<int64_t>() + k);
        const int scanned = result->timing_info->partitions_scanned;
        endor::require(scanned > 0 && scanned <= coarse_params->k, "Invalid upstream scanned-partition count");
        auto pids = candidates->ids.contiguous();
        const auto *p = pids.data_ptr<int64_t>();
        std::unordered_set<int64_t> seen;
        for (int rank = 0; rank < scanned; ++rank)
        {
            endor::require(p[rank] >= 0 && p[rank] < int64_t(list_sizes.size()) && seen.insert(p[rank]).second, "Invalid/repeated candidate list");
            out.lists.push_back(p[rank]);
            // serial_scan evaluates every vector in each visited list once.
            out.distances += list_sizes[p[rank]];
        }
        return out;
    }

private:
    // One level of the index, without maintenance.
    shared_ptr<QuakeIndex> make_index(shared_ptr<QuakeIndex> parent, shared_ptr<faiss::DynamicInvertedLists> store, int level)
    {
        auto out = std::make_shared<QuakeIndex>(level);
        out->metric_ = metric;
        out->parent_ = parent;
        out->partition_manager_ = std::make_shared<PartitionManager>();
        out->partition_manager_->parent_ = parent;
        out->partition_manager_->partition_store_ = store;
        out->partition_manager_->curr_partition_id_ = store->nlist;
        out->build_params_ = std::make_shared<IndexBuildParams>();
        out->build_params_->nlist = store->nlist;
        out->build_params_->num_workers = 0;
        out->build_params_->use_numa = false;
        // Deliberately never construct/initialize a MaintenancePolicy.
        out->query_coordinator_ = std::make_shared<QueryCoordinator>(parent, out->partition_manager_, nullptr, metric, level, 0, false, 1);
        return out;
    }
};
