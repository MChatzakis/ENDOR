#pragma once
// Incremental scans over the shared IVF index, by its metric (raw inner product or squared L2).
// LAET-IVF, Auncel, PCE-IVFPQ and QBAT-IVF decide when to stop from intermediate results or a
// prediction, so they scan one list at a time, never rescanning one:
//
//     ENDORIVFSearch scan(index, query, k);  // ranks all centroids
//     while (not done)
//         scan.scan();                  // scans the next nearest list
//     return scan.result();             // IDs and distance count
//
// ENDORFeatureDistances turns the index's values into nonnegative distances for their models.
#include "endor_ivf.hpp"
#include <faiss/utils/Heap.h>
#include <faiss/utils/distances.h>

namespace endor
{
    // Squared distances for model features, from a shared index's values: a squared L2 distance as it
    // is, and an inner product q.x lifted to ||q||^2 + M^2 - 2 q.x, where M is the largest norm.
    struct ENDORFeatureDistances
    {
        // `shift` is the lift's constant part, and `upper` the largest possible squared distance,
        // (||q|| + M)^2, under either metric.
        bool inner_product;
        double shift, upper;
        ENDORFeatureDistances(const float *q, int d, double max_norm2, bool inner_product) : inner_product(inner_product)
        {
            double norm2 = 0;
            for (int j = 0; j < d; ++j)
                norm2 += double(q[j]) * q[j];
            shift = norm2 + max_norm2;
            upper = std::pow(std::sqrt(norm2) + std::sqrt(max_norm2), 2);
        }
        // Only model features use the lift; all neighbor ordering remains by the raw values.
        // Missing heap entries get a finite worst-case feature for small lists.
        double distance(float value) const
        {
            if (!std::isfinite(value))
                return upper;
            return inner_product ? std::max(0.0, shift - 2 * value) : value;
        }
    };

    struct ENDORIVFSearch
    {
        faiss::IndexIVFFlat &index;
        // Inner product keeps the largest scores; L2 the smallest distances.
        bool inner_product;
        int k, scanned = 0;
        uint64_t distance_count;
        // coarse and lists: every centroid's score (or distance) and list, best first.
        // scores and ids: the heap of the current top-k: scores (or distances) and IDs.
        std::vector<float> coarse, scores;
        std::vector<faiss::idx_t> lists, ids;
        std::unique_ptr<faiss::InvertedListScanner> scanner;
        // The distance count starts at nlist: ranking the centroids compares the query with each.
        ENDORIVFSearch(faiss::IndexIVFFlat &index, const float *query, int k) : index(index), inner_product(index.metric_type == faiss::METRIC_INNER_PRODUCT), k(k), distance_count(index.nlist), coarse(index.nlist), scores(k), lists(index.nlist), ids(k), scanner(index.get_InvertedListScanner(false, nullptr, nullptr))
        {
            index.quantizer->search(1, query, index.nlist, coarse.data(), lists.data());
            scanner->set_query(query);
            // The scanner keeps a min-heap of scores on inner product, a max-heap of distances on L2.
            if (inner_product)
                faiss::minheap_heapify(k, scores.data(), ids.data());
            else
                faiss::maxheap_heapify(k, scores.data(), ids.data());
        }
        // Scan the next nearest list into the top-k.
        void scan()
        {
            require(scanned < int(lists.size()), "IVF scan exceeded candidate lists");
            auto list = lists[scanned];
            scanner->set_list(list, coarse[scanned]);
            faiss::InvertedLists::ScopedCodes codes(index.invlists, list);
            faiss::InvertedLists::ScopedIds labels(index.invlists, list);
            size_t count = index.invlists->list_size(list);
            scanner->scan_codes(count, codes.get(), labels.get(), scores.data(), ids.data(), k);
            distance_count += count;
            ++scanned;
        }
        // The current top-k, best first (largest score, or smallest distance), ties broken by ID.
        // Unfilled slots come last, with ID -1.
        std::vector<std::pair<float, int64_t>> ordered() const
        {
            std::vector<std::pair<float, int64_t>> result;
            for (int j = 0; j < k; ++j)
                result.emplace_back(scores[j], ids[j]);
            std::sort(result.begin(), result.end(), [&](auto a, auto b)
            {
                if (a.first != b.first)
                    return inner_product ? a.first > b.first : a.first < b.first;
                return a.second < b.second;
            });
            return result;
        }
        // The answer: IDs without the unfilled slots, and every distance computed.
        ENDORResult result() const
        {
            ENDORResult out;
            for (auto [score, id] : ordered())
                if (id >= 0)
                    out.ids.push_back(id);
            out.distance_count = distance_count;
            return out;
        }
    };

    // The list that holds each row of an IVF index.
    inline std::vector<int> ivf_row_lists(const faiss::IndexIVF &index)
    {
        std::vector<int> row_list(index.ntotal);
        for (size_t list = 0; list < index.nlist; ++list)
        {
            faiss::InvertedLists::ScopedIds ids(index.invlists, list);
            for (size_t j = 0; j < index.invlists->list_size(list); ++j)
                row_list[ids[j]] = int(list);
        }
        return row_list;
    }

    // The M of ENDORFeatureDistances for an IVF index's centroids: the largest norm of the base
    // vectors (`base_max_norm2`) and of the centroids, so that a lifted centroid distance is never
    // negative, even for small-norm synthetic datasets with normalized centroids.
    inline double ivf_lift_norm2(const faiss::IndexIVF &index, double base_max_norm2)
    {
        auto *centroids = dynamic_cast<const faiss::IndexFlat *>(index.quantizer);
        require(centroids != nullptr, "Expected a flat coarse quantizer");
        double max_norm2 = base_max_norm2;
        for (size_t list = 0; list < index.nlist; ++list)
        {
            const float *c = centroids->get_xb() + list * index.d;
            double norm2 = 0;
            for (int j = 0; j < index.d; ++j)
                norm2 += double(c[j]) * c[j];
            max_norm2 = std::max(max_norm2, norm2);
        }
        return max_norm2;
    }
} // namespace endor
