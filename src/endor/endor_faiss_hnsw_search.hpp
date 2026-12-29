#pragma once
// One query's search of the shared Faiss HNSW graph, as Faiss itself runs it: faiss::HNSW::search
// with a bounded queue and the default method (search_impl and search_from_candidates_fixVT in
// src/commons/faiss/faiss/impl/HNSW.cpp), with hooks for the methods that run inside that loop:
// PiP-faiss stops after an expansion, and Ada-Ef-faiss collects the first base-layer distances,
// then sets a new efSearch. With the plain hooks it returns exactly what IndexHNSW::search
// returns, with REM-HNSW's distance count.
//
// It uses Faiss's own pieces: the upper-layer descent (hnsw_detail::greedy_update_nearest), the
// candidate heap (MinimaxHeapT), the top-k heap (HeapResultHandler), the reusable visited table
// and the storage's distance computer, which evaluates base-layer neighbours four at a time.
// Inner-product indexes order by similarity (larger is better), as Faiss does
// (HNSW::is_similarity): the hooks then see inner products.
#include "endor_faiss_hnsw.hpp"
#include <faiss/impl/HNSW.h>
#include <faiss/impl/ResultHandler.h>
#include <faiss/impl/VisitedTable.h>
#include <faiss/impl/hnsw/MinimaxHeap.h>
#include <faiss/utils/Heap.h>
#include <type_traits>

namespace endor
{
    // Faiss's candidate heap for a result order C: CMax (smaller is better) for distances, CMin for
    // similarities (HC_for in faiss/impl/HNSW.cpp).
    template <class C>
    using ENDORFaissCandidates = faiss::MinimaxHeapT<std::conditional_t<std::is_same_v<C, faiss::HNSW::C_similarity>, faiss::CMin<float, int32_t>, faiss::CMax<float, int32_t>>>;

    // Give a candidate heap room for `capacity` entries. A smaller heap first drops its worst entries,
    // as push() does when it is full (processed entries, with ID -1, count as entries there too).
    template <class Candidates>
    void resize_candidates(Candidates &candidates, int capacity)
    {
        using HC = typename Candidates::HC;
        while (candidates.k > capacity)
        {
            if (candidates.ids[0] != -1)
                --candidates.nvalid;
            faiss::heap_pop<HC>(candidates.k--, candidates.dis.data(), candidates.ids.data());
        }
        candidates.n = capacity;
        candidates.ids.resize(capacity);
        candidates.dis.resize(capacity);
    }

    // The plain hooks: Faiss's own search at efSearch `ef`. A method's hooks provide the same members.
    struct ENDORFaissPlainSearch
    {
        int ef; // efSearch: the number of closer candidates that stops the search
        // Whether the stopping rule applies now.
        bool stopping() const { return true; }
        // Every base-layer distance, the entry point's first, as it is evaluated and before it is added.
        template <class Candidates>
        void evaluated(float, Candidates &)
        {
        }
        // After each base-layer expansion, with Faiss's top-k heap (k slots; unfilled ones have ID -1):
        // true stops the search.
        bool expanded(const float *, const faiss::idx_t *, int) { return false; }
    };

    // The base layer: search_from_candidates_fixVT at level 0, with the hooks. Returns the distances it
    // computed.
    template <class C, class Hooks>
    uint64_t faiss_hnsw_base_layer(const faiss::HNSW &hnsw, faiss::DistanceComputer &qdis, faiss::HeapResultHandler<C> &res, ENDORFaissCandidates<C> &candidates, faiss::VisitedTable &vt, Hooks &hooks)
    {
        uint64_t ndis = 0;
        vt.reserve(hooks.ef);
        float threshold = res.threshold;
        for (int i = 0; i < candidates.size(); i++)
        {
            faiss::idx_t v1 = candidates.ids[i];
            float d = candidates.dis[i];
            hooks.evaluated(d, candidates);
            if (C::cmp(threshold, d) && res.add_result(d, v1))
                threshold = res.threshold;
            vt.set(v1);
        }
        int nstep = 0;
        while (candidates.size() > 0)
        {
            float d0 = 0;
            int v0 = candidates.pop_min(&d0);
            // Faiss's stopping rule: efSearch candidates already seen are closer than this one.
            if (hnsw.check_relative_distance && hooks.stopping() && candidates.count_below(d0) >= hooks.ef)
                break;
            size_t begin, end;
            hnsw.neighbor_range(v0, 0, &begin, &end);
            size_t jmax = begin;
            for (size_t j = begin; j < end; j++)
            {
                if (hnsw.neighbors[j] < 0)
                    break;
                vt.prefetch(hnsw.neighbors[j]);
                jmax += 1;
            }
            threshold = res.threshold;
            auto add = [&](faiss::idx_t id, float dis)
            {
                hooks.evaluated(dis, candidates);
                if (C::cmp(threshold, dis) && res.add_result(dis, id))
                    threshold = res.threshold;
                candidates.push(id, dis);
            };
            // Unvisited neighbours, four distances at a time as DefaultCandidateDistanceEvaluator does.
            int counter = 0;
            faiss::HNSW::storage_idx_t saved[4];
            for (size_t j = begin; j < jmax; j++)
            {
                int v1 = hnsw.neighbors[j];
                saved[counter] = v1;
                counter += vt.set(v1) ? 1 : 0;
                if (counter == 4)
                {
                    float d[4];
                    qdis.distances_batch_4(saved[0], saved[1], saved[2], saved[3], d[0], d[1], d[2], d[3]);
                    for (int i = 0; i < 4; ++i)
                        add(saved[i], d[i]);
                    ndis += 4;
                    counter = 0;
                }
            }
            for (int i = 0; i < counter; ++i)
                add(saved[i], qdis(saved[i]));
            ndis += counter;
            if (hooks.expanded(res.heap_dis, res.heap_ids, int(res.k)))
                break;
            nstep++;
            if (!hnsw.check_relative_distance && nstep > hooks.ef)
                break;
        }
        return ndis;
    }

    // One search with the hooks: the k IDs, nearest first (-1 pads an incomplete top-k), and every
    // distance computed, the entry point's and the upper layers' included. `capacity` is the
    // candidate heap's size, which Faiss sets to max(efSearch, k).
    template <class C, class Hooks>
    ENDORResult faiss_hnsw_search_as(const faiss::IndexHNSWFlat &index, const float *query, int k, int capacity, Hooks &hooks)
    {
        const faiss::HNSW &hnsw = index.hnsw;
        std::unique_ptr<faiss::DistanceComputer> qdis(index.storage->get_distance_computer());
        qdis->set_query(query);
        faiss::VisitedTable &vt = faiss::VisitedTable::get_reusable(index.ntotal, hnsw.use_visited_hashset);
        std::vector<float> heap_dis(k);
        std::vector<faiss::idx_t> heap_ids(k);
        faiss::heap_heapify<C>(k, heap_dis.data(), heap_ids.data());
        faiss::HeapResultHandler<C> res(k, heap_dis.data(), heap_ids.data());
        uint64_t count = 0;
        if (hnsw.entry_point != -1)
        {
            // The upper layers: Faiss's greedy descent from the entry point, whose distance Faiss's
            // counter omits.
            faiss::HNSW::storage_idx_t nearest = hnsw.entry_point;
            float d_nearest = (*qdis)(nearest);
            count = 1;
            for (int level = hnsw.max_level; level >= 1; level--)
                count += faiss::hnsw_detail::greedy_update_nearest(hnsw, *qdis, level, nearest, d_nearest).ndis;
            ENDORFaissCandidates<C> candidates(capacity);
            candidates.push(nearest, d_nearest);
            count += faiss_hnsw_base_layer<C>(hnsw, *qdis, res, candidates, vt, hooks);
        }
        vt.advance();
        faiss::heap_reorder<C>(k, heap_dis.data(), heap_ids.data());
        return {{heap_ids.begin(), heap_ids.end()}, count, {}};
    }
    // The same, in the index's order: similarity for inner product, distance for L2.
    template <class Hooks>
    ENDORResult faiss_hnsw_search(const faiss::IndexHNSWFlat &index, const float *query, int k, int capacity, Hooks &hooks)
    {
        if (index.hnsw.is_similarity)
            return faiss_hnsw_search_as<faiss::HNSW::C_similarity>(index, query, k, capacity, hooks);
        return faiss_hnsw_search_as<faiss::HNSW::C_distance>(index, query, k, capacity, hooks);
    }
    // Faiss's own search at efSearch `ef`.
    inline ENDORResult faiss_hnsw_search(const faiss::IndexHNSWFlat &index, const float *query, int k, int ef)
    {
        ENDORFaissPlainSearch plain{ef};
        return faiss_hnsw_search(index, query, k, std::max(ef, k), plain);
    }
} // namespace endor
