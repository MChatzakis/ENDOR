#pragma once
// PiP-faiss: Patience in Proximity inside Faiss's own HNSW search, on the shared Faiss graph
// (endor_faiss_hnsw_search.hpp). PiP's rule is the one of its hnswlib version
// (searchBaseLayerSTWithPatienceInProximity in ../PiP/hnswlib/hnswalg.h): after each expanded base-layer
// node, once the top-k is full, compare it with the top-k after the previous expansion; while at
// least a `saturation` share of it is unchanged, a counter grows (otherwise it restarts at 0),
// and the search stops when the counter reaches `patience`. Faiss's top-k heap is the top-k of
// hnswlib's efSearch-sized result set, and efSearch bounds Faiss's search as it bounds hnswlib's.
#include "../../endor/endor_faiss_hnsw_search.hpp"
#include <algorithm>
#include <climits>
#include <unordered_set>

namespace pip_faiss
{
    // One setting: patience INT_MAX disables the rule (plain Faiss HNSW search).
    struct Setting
    {
        int patience;
        double saturation;
    };

    // PiP's rule as hooks of the Faiss search.
    struct Patience : endor::ENDORFaissPlainSearch
    {
        float saturation;
        int patience;
        int stable = 0;
        std::vector<faiss::idx_t> previous; // the top-k after the previous expansion, once full
        bool expanded(const float *, const faiss::idx_t *ids, int k)
        {
            if (std::find(ids, ids + k, faiss::idx_t(-1)) != ids + k)
                return false; // fewer than k results so far
            int intersection = 0;
            if (!previous.empty())
            {
                std::unordered_set<faiss::idx_t> previous_set(previous.begin(), previous.end());
                for (int i = 0; i < k; ++i)
                    intersection += int(previous_set.count(ids[i]));
            }
            float phi = float(intersection) / float(k);
            stable = phi >= saturation ? stable + 1 : 0;
            if (stable >= patience)
                return true;
            previous.assign(ids, ids + k);
            return false;
        }
    };

    // One PiP-faiss search at efSearch `ef_search` (at least k).
    inline endor::ENDORResult search(const faiss::IndexHNSWFlat &index, const float *query, int k, int ef_search, const Setting &setting)
    {
        if (setting.patience == INT_MAX)
            return endor::faiss_hnsw_search(index, query, k, ef_search);
        Patience hooks;
        hooks.ef = ef_search;
        hooks.saturation = float(setting.saturation);
        hooks.patience = setting.patience;
        return endor::faiss_hnsw_search(index, query, k, std::max(ef_search, k), hooks);
    }
} // namespace pip_faiss
