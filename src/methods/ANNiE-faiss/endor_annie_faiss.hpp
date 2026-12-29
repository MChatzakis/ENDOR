#pragma once
// ANNiE-faiss: ANNiE on the shared Faiss HNSW graph, for comparing ANNiE across the two HNSW
// backends. ANNiE's search is its own traversal, not hnswlib's ordinary search: a best-first walk
// of the base layer that adds every unvisited neighbour as a candidate, with no efSearch bound,
// until its turning point (phase 1), and then until its predicted budget (phase 2). This file runs
// that traversal, and ANNiE's label search, features, clustering coefficients and turning-point
// tuning, on Faiss's graph with Faiss's pieces: the upper-layer descent
// (hnsw_detail::greedy_update_nearest, counted as REM-HNSW counts it), the base layer's neighbour
// lists in Faiss's order, the storage's distance computer and the reusable visited table.
// Everything else is ANNiE's port on hnswlib (../ANNiE/src/annie_e2e.h), followed step by step and reused
// where it does not touch the graph: the feature row, the model input, the predictor and the
// budget. Distances are as ANNiE's hnswlib version sees them: squared L2, or on inner product the
// lift |q|^2 + M^2 - 2 q.x (ENDORCountingSpace with lift), computed from Faiss's q.x.
//
// The training features are the online search's turning-point snapshot, taken by the same
// function, so online features equal training features by construction.
#include "../ANNiE/endor_annie_common.hpp"
#include "../../endor/endor_faiss_hnsw.hpp"
#include <faiss/impl/HNSW.h>
#include <faiss/impl/VisitedTable.h>
#include <unordered_set>

namespace annie_faiss
{
    using annie::CandidateQueue;
    using annie::Pair;
    using annie::ResultQueue;
    using annie::tableint;
    using BitGraph = annie::Graph::BitGraph;

    // The Faiss graph as ANNiE-faiss reads it, with the largest squared base norm for the lift.
    struct Graph
    {
        const faiss::IndexHNSWFlat &index;
        double max_norm2;
        const faiss::HNSW &hnsw() const { return index.hnsw; }
    };

    // One query's distances: Faiss's distance computer, as ANNiE's hnswlib version sees them.
    struct Query
    {
        std::unique_ptr<faiss::DistanceComputer> qdis;
        bool inner_product;
        double norm2 = 0, max_norm2;
        Query(const Graph &graph, const float *q) : qdis(graph.index.storage->get_distance_computer()), inner_product(graph.hnsw().is_similarity), max_norm2(graph.max_norm2)
        {
            qdis->set_query(q);
            if (inner_product)
                for (int j = 0; j < graph.index.d; ++j)
                    norm2 += double(q[j]) * q[j];
        }
        // ANNiE's distance for one of Faiss's (a squared L2 distance, or an inner product).
        float lift(float faiss_distance) const { return inner_product ? float(std::max(0.0, norm2 + max_norm2 - 2 * double(faiss_distance))) : faiss_distance; }
        float operator()(tableint id) const { return lift((*qdis)(id)); }
    };

    // The base-layer entry: Faiss's greedy descent from the entry point. `count` gets the distances it
    // computed, the entry point's included.
    inline tableint descend(const Graph &graph, Query &query, float &distance, int &count)
    {
        const auto &hnsw = graph.hnsw();
        faiss::HNSW::storage_idx_t nearest = hnsw.entry_point;
        float d_nearest = (*query.qdis)(nearest);
        count = 1;
        for (int level = hnsw.max_level; level >= 1; level--)
            count += int(faiss::hnsw_detail::greedy_update_nearest(hnsw, *query.qdis, level, nearest, d_nearest).ndis);
        distance = query.lift(d_nearest);
        return tableint(nearest);
    }

    // A node's base-layer neighbours, in Faiss's order (the list ends at the first -1).
    template <class Visit>
    void for_each_neighbour(const faiss::HNSW &hnsw, tableint node, Visit &&visit)
    {
        size_t begin, end;
        hnsw.neighbor_range(node, 0, &begin, &end);
        for (size_t j = begin; j < end; ++j)
        {
            int neighbour = hnsw.neighbors[j];
            if (neighbour < 0)
                break;
            if (!visit(tableint(neighbour)))
                return;
        }
    }

    // reach_turning_point of ANNiE's hnswlib (../ANNiE/src/hnswlib/hnswalg.h): the top-k is full, and the
    // smallest of the last `window_size` expanded distances exceeds the update_k-th best distance.
    inline bool reach_turning_point(const ResultQueue &topk, float bound, const std::vector<float> &hops, int k, int window_size)
    {
        if (int(topk.size()) < k || int(hops.size()) < window_size)
            return false;
        std::vector<float> last_window(hops.end() - window_size, hops.end());
        std::sort(last_window.begin(), last_window.end());
        return last_window[0] > bound;
    }

    // do_bfs_bitset_4 of ANNiE's hnswlib (../ANNiE/src/hnswlib/hnswalg.h), unchanged: for each of the first k nodes,
    // the nodes first reached in 1 to 4 hops within the subgraph.
    inline void do_bfs_bitset_4(const BitGraph &G, int k, std::vector<int> &visited_all)
    {
        const int W = G.W;
        visited_all.resize(k * 4, 0);
        uint64_t visited[16], frontier[16], accum[16];
        for (int s = 0; s < k; ++s)
        {
            for (int w = 0; w < W; ++w)
                visited[w] = 0ULL;
            visited[s >> 6] |= 1ULL << (s & 63);
            int cnt = 0;
            {
                const uint64_t *__restrict rs = G.row(s);
                for (int w = 0; w < W; ++w)
                {
                    frontier[w] = rs[w] & ~visited[w];
                    cnt += annie::Graph::popcnt64(frontier[w]);
                }
                visited_all[s * 4 + 0] = cnt;
                for (int w = 0; w < W; ++w)
                    visited[w] |= frontier[w];
            }
            bool empty = true;
            for (int w = 0; w < W; ++w)
                if (frontier[w])
                {
                    empty = false;
                    break;
                }
            if (empty)
            {
                visited_all[s * 4 + 1] = visited_all[s * 4 + 2] = visited_all[s * 4 + 3] = 0;
                continue;
            }
            auto expand_once = [&](int out_idx)
            {
                for (int w = 0; w < W; ++w)
                    accum[w] = 0ULL;
                for (int blk = 0; blk < W; ++blk)
                {
                    uint64_t f = frontier[blk];
                    while (f)
                    {
                        uint64_t x = f & -f;
                        int bit = __builtin_ctzll(f);
                        int u = (blk << 6) + bit;
                        const uint64_t *__restrict ru = G.row(u);
                        for (int w = 0; w < W; ++w)
                            accum[w] |= ru[w];
                        f ^= x;
                    }
                }
                int c = 0;
                for (int w = 0; w < W; ++w)
                {
                    frontier[w] = accum[w] & ~visited[w];
                    c += annie::Graph::popcnt64(frontier[w]);
                }
                visited_all[out_idx] = c;
                for (int w = 0; w < W; ++w)
                    visited[w] |= frontier[w];
                for (int w = 0; w < W; ++w)
                    if (frontier[w])
                        return true;
                return false;
            };
            if (!expand_once(s * 4 + 1))
            {
                visited_all[s * 4 + 2] = visited_all[s * 4 + 3] = 0;
                continue;
            }
            if (!expand_once(s * 4 + 2))
            {
                visited_all[s * 4 + 3] = 0;
                continue;
            }
            (void)expand_once(s * 4 + 3);
        }
    }

    // annie::subgraph_bitset on Faiss's neighbour lists: the edges among `nodes`, by position.
    inline BitGraph subgraph_bitset(const Graph &graph, const std::vector<int> &nodes)
    {
        const int n = int(nodes.size());
        int cap = 1;
        while (cap < 4 * n)
            cap <<= 1;
        thread_local std::vector<int> keys;
        thread_local std::vector<uint16_t> slots;
        keys.assign(cap, -1);
        slots.resize(cap);
        auto home = [cap](int id) { return int((uint32_t)id * 2654435761u) & (cap - 1); };
        for (int i = 0; i < n; ++i)
        {
            int h = home(nodes[i]);
            while (keys[h] != -1 && keys[h] != nodes[i])
                h = (h + 1) & (cap - 1);
            if (keys[h] == -1)
            {
                keys[h] = nodes[i];
                slots[h] = uint16_t(i);
            }
        }
        BitGraph bg(n);
        for (int i = 0; i < n; ++i)
        {
            uint64_t *row = bg.row(i);
            for_each_neighbour(graph.hnsw(), tableint(nodes[i]), [&](tableint neighbour)
            {
                int h = home(int(neighbour));
                while (keys[h] != -1 && keys[h] != int(neighbour))
                    h = (h + 1) & (cap - 1);
                if (keys[h] != -1)
                    row[slots[h] >> 6] |= 1ULL << (slots[h] & 63);
                return true;
            });
        }
        return bg;
    }

    // annie::collect_turning_point on Faiss's graph: the turning-point snapshot. topk and frontier
    // are copies, so the search can continue.
    inline void collect_turning_point(const Graph &graph, int ndc, ResultQueue topk, CandidateQueue frontier, int node_num, int k, FeatureCollector *fc)
    {
        fc->converge_ndc = ndc;
        fc->converge_hop = int(fc->converge_hop_ids.size());
        while (!topk.empty())
        {
            fc->converge_nn_dists.push_back(topk.top().first);
            fc->converge_nn_ids.push_back(int(topk.top().second));
            topk.pop();
        }
        std::vector<Pair> all;
        const size_t num_popped = fc->converge_hop_ids.size();
        all.reserve(num_popped + node_num);
        for (size_t i = 0; i < num_popped; ++i)
            all.emplace_back(fc->converge_hop_distances[i], tableint(fc->converge_hop_ids[i]));
        while (all.size() < node_num + num_popped && !frontier.empty())
        {
            all.emplace_back(-frontier.top().first, frontier.top().second);
            frontier.pop();
        }
        std::sort(all.begin(), all.end());
        if (int(all.size()) > node_num)
            all.resize(node_num);
        for (const auto &p : all)
        {
            fc->candidates.push_back(int(p.second));
            fc->candidates_dists.push_back(p.first);
        }
        auto bg = subgraph_bitset(graph, fc->candidates);
        do_bfs_bitset_4(bg, k, fc->visited_all);
    }

    // annie::search on Faiss's graph. budget_fn(model input row) returns the NDC budget of phase 2.
    // With `phase1_only`, the search is the training search instead
    // (searchBaseLayer4SteinerDelta0PredictionFeat): it stops at the turning point, or when no
    // candidate is left, and fc_out (if given) gets its snapshot either way; stats->phase1_ndc is the
    // NDC there. Returns the k results, nearest first.
    template <class BudgetFn>
    std::vector<int64_t> search(const Graph &graph, const float *q, int k, int update_k, int window_size, int node_num, const std::vector<float> &coefs, BudgetFn &&budget_fn, annie::SearchStats *stats, FeatureCollector *fc_out = nullptr, bool phase1_only = false)
    {
        using clock = std::chrono::steady_clock;
        const auto &hnsw = graph.hnsw();
        Query query(graph, q);
        faiss::VisitedTable &visited = faiss::VisitedTable::get_reusable(graph.index.ntotal, hnsw.use_visited_hashset);
        FeatureCollector fc;
        std::priority_queue<float> topkk;
        ResultQueue topk;
        CandidateQueue candidates;
        float dist;
        int ndc;
        const tableint ep = descend(graph, query, dist, ndc);
        candidates.emplace(-dist, ep);
        topk.emplace(dist, ep);
        topkk.emplace(dist);
        fc.dist_start = dist;
        visited.set(ep);

        bool predicted = false;
        int budget = 0;
        while (!candidates.empty())
        {
            Pair cur = candidates.top();
            candidates.pop();
            if (!predicted)
            {
                fc.converge_hop_ids.push_back(int(cur.second));
                fc.converge_hop_distances.push_back(-cur.first);
            }
            if (!predicted && reach_turning_point(topk, topkk.top(), fc.converge_hop_distances, k, window_size))
            {
                predicted = true;
                stats->phase1_ndc = ndc;
                if (phase1_only)
                {
                    if (fc_out)
                        collect_turning_point(graph, ndc, topk, candidates, node_num, k, &fc);
                    break;
                }
                auto t0 = clock::now();
                collect_turning_point(graph, ndc, topk, candidates, node_num, k, &fc);
                std::vector<double> row = annie::model_input(annie::feature_row(fc, coefs), q, size_t(graph.index.d));
                auto t1 = clock::now();
                budget = budget_fn(row);
                auto t2 = clock::now();
                stats->feature_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
                stats->predict_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
                stats->budget = budget;
                if (ndc >= budget)
                    break;
            }
            bool spent = false;
            for_each_neighbour(hnsw, cur.second, [&](tableint cand)
            {
                if (!visited.set(cand))
                    return true;
                float d = query(cand);
                ++ndc;
                candidates.emplace(-d, cand);
                if (int(topk.size()) < k || d < topk.top().first)
                {
                    topk.emplace(d, cand);
                    if (!predicted)
                        fc.nnset_updates++;
                    if (int(topk.size()) > k)
                        topk.pop();
                }
                if (!predicted && (int(topkk.size()) < update_k || d < topkk.top()))
                {
                    topkk.emplace(d);
                    if (int(topkk.size()) > update_k)
                        topkk.pop();
                }
                spent = predicted && ndc >= budget;
                return !spent;
            });
            if (spent)
                break;
        }
        if (phase1_only && !predicted)
        {
            // No turning point: the training search's snapshot when the candidates run out.
            stats->phase1_ndc = ndc;
            if (fc_out)
                collect_turning_point(graph, ndc, topk, candidates, node_num, k, &fc);
        }
        visited.advance();
        stats->ndc = ndc;
        std::vector<int64_t> ids(topk.size());
        for (size_t i = ids.size(); i-- > 0; topk.pop())
            ids[i] = int64_t(topk.top().second);
        if (fc_out)
            *fc_out = std::move(fc);
        return ids;
    }

    // The training features: the phase-1 search's snapshot (annie::training_features).
    inline std::array<float, annie::kNumFeatures> training_features(const Graph &graph, const float *q, int k, int update_k, int window_size, int node_num, const std::vector<float> &coefs)
    {
        FeatureCollector fc;
        annie::SearchStats stats;
        search(graph, q, k, update_k, window_size, node_num, coefs, [](const std::vector<double> &) { return 0; }, &stats, &fc, true);
        return annie::feature_row(fc, coefs);
    }

    // The label: the NDC at which ANNiE's label search (searchBaseLayer4SteinerLabel with
    // endor_hierarchy) first holds ceil(recall * k) true neighbours in its top-k, counted by ID and
    // with evictions, or annie::kLabelCap if it gets there first.
    inline int qe_label(const Graph &graph, const float *q, const int *groundtruth, int k, float recall)
    {
        const auto &hnsw = graph.hnsw();
        std::unordered_set<int64_t> groundtruth_set(groundtruth, groundtruth + k);
        const int target = int(std::ceil(recall * k));
        Query query(graph, q);
        faiss::VisitedTable &visited = faiss::VisitedTable::get_reusable(graph.index.ntotal, hnsw.use_visited_hashset);
        float first;
        int ndc;
        const tableint ep = descend(graph, query, first, ndc);
        std::priority_queue<std::pair<float, tableint>> topk;
        CandidateQueue frontier;
        topk.emplace(first, ep);
        frontier.emplace(-first, ep);
        visited.set(ep);
        int hits = int(groundtruth_set.count(ep));
        int label = hits >= target ? ndc : -1;
        while (label < 0 && !frontier.empty())
        {
            auto current = frontier.top().second;
            frontier.pop();
            for_each_neighbour(hnsw, current, [&](tableint node)
            {
                if (!visited.set(node))
                    return true;
                float distance = query(node);
                ++ndc;
                if (ndc >= annie::kLabelCap)
                {
                    label = annie::kLabelCap;
                    return false;
                }
                frontier.emplace(-distance, node);
                if (int(topk.size()) < int(groundtruth_set.size()) || distance < topk.top().first)
                {
                    topk.emplace(distance, node);
                    hits += int(groundtruth_set.count(node));
                    if (topk.size() > groundtruth_set.size())
                    {
                        hits -= int(groundtruth_set.count(topk.top().second));
                        topk.pop();
                    }
                }
                if (hits >= target)
                {
                    label = ndc;
                    return false;
                }
                return true;
            });
        }
        visited.advance();
        return label < 0 ? annie::kLabelCap : std::min(annie::kLabelCap, label);
    }

    // annie::clustering_coefficients on Faiss's base layer: Fagiolo's directed clustering coefficient
    // on the symmetrised graph A + A^T, by node.
    inline std::vector<float> clustering_coefficients(const Graph &graph)
    {
        const int64_t n = graph.index.ntotal;
        const auto &hnsw = graph.hnsw();
        auto sorted_out_list = [&](int64_t i, std::vector<int> &buf)
        {
            buf.clear();
            for_each_neighbour(hnsw, tableint(i), [&](tableint neighbour)
            {
                if (int64_t(neighbour) != i)
                    buf.push_back(int(neighbour));
                return true;
            });
            std::sort(buf.begin(), buf.end());
            buf.erase(std::unique(buf.begin(), buf.end()), buf.end());
        };
        std::vector<int64_t> out_ptr(n + 1, 0);
#pragma omp parallel
        {
            std::vector<int> buf;
#pragma omp for schedule(dynamic, 4096)
            for (int64_t i = 0; i < n; ++i)
            {
                sorted_out_list(i, buf);
                out_ptr[i + 1] = int64_t(buf.size());
            }
        }
        for (int64_t i = 0; i < n; ++i)
            out_ptr[i + 1] += out_ptr[i];
        std::vector<int> out_cols(out_ptr[n]);
#pragma omp parallel
        {
            std::vector<int> buf;
#pragma omp for schedule(dynamic, 4096)
            for (int64_t i = 0; i < n; ++i)
            {
                sorted_out_list(i, buf);
                std::copy(buf.begin(), buf.end(), out_cols.begin() + out_ptr[i]);
            }
        }
        std::vector<int64_t> in_ptr(n + 1, 0);
        for (int v : out_cols)
            in_ptr[v + 1]++;
        for (int64_t i = 0; i < n; ++i)
            in_ptr[i + 1] += in_ptr[i];
        std::vector<int> in_cols(out_ptr[n]);
        {
            std::vector<int64_t> pos(in_ptr.begin(), in_ptr.end() - 1);
            for (int64_t i = 0; i < n; ++i)
                for (int64_t e = out_ptr[i]; e < out_ptr[i + 1]; ++e)
                    in_cols[pos[out_cols[e]]++] = int(i);
        }
#pragma omp parallel for schedule(dynamic, 4096)
        for (int64_t i = 0; i < n; ++i)
            std::sort(in_cols.begin() + in_ptr[i], in_cols.begin() + in_ptr[i + 1]);
        auto merge = [&](int64_t i, auto &&emit)
        {
            int64_t ao = out_ptr[i], eo = out_ptr[i + 1], ai = in_ptr[i], ei = in_ptr[i + 1];
            while (ao < eo && ai < ei)
            {
                int o = out_cols[ao], iv = in_cols[ai];
                if (o == iv)
                {
                    emit(o, 2);
                    ++ao;
                    ++ai;
                }
                else if (o < iv)
                {
                    emit(o, 1);
                    ++ao;
                }
                else
                {
                    emit(iv, 1);
                    ++ai;
                }
            }
            for (; ao < eo; ++ao)
                emit(out_cols[ao], 1);
            for (; ai < ei; ++ai)
                emit(in_cols[ai], 1);
        };
        std::vector<int64_t> sym_ptr(n + 1, 0);
#pragma omp parallel for schedule(dynamic, 4096)
        for (int64_t i = 0; i < n; ++i)
        {
            int64_t c = 0;
            merge(i, [&](int, int8_t) { ++c; });
            sym_ptr[i + 1] = c;
        }
        for (int64_t i = 0; i < n; ++i)
            sym_ptr[i + 1] += sym_ptr[i];
        std::vector<int> sym_data(sym_ptr[n]);
        std::vector<int8_t> sym_w(sym_ptr[n]);
#pragma omp parallel for schedule(dynamic, 4096)
        for (int64_t i = 0; i < n; ++i)
        {
            int64_t p = sym_ptr[i];
            merge(i, [&](int v, int8_t w)
            {
                sym_data[p] = v;
                sym_w[p] = w;
                ++p;
            });
        }
        std::vector<float> coef(n, 0.0f);
#pragma omp parallel for schedule(dynamic, 4096)
        for (int64_t i = 0; i < n; ++i)
        {
            int64_t s = sym_ptr[i], e = sym_ptr[i + 1];
            int64_t d_tot = 0, d_bi = 0;
            for (int64_t x = s; x < e; ++x)
            {
                d_tot += sym_w[x];
                if (sym_w[x] == 2)
                    ++d_bi;
            }
            if (d_tot < 2)
                continue;
            double denom = 2.0 * (d_tot * (d_tot - 1) - 2 * d_bi);
            if (denom == 0.0)
                continue;
            double tri = 0.0;
            for (int64_t x = s; x < e; ++x)
            {
                int64_t j = sym_data[x], w_ij = sym_w[x];
                int64_t ia = sym_ptr[j], ea = sym_ptr[j + 1], ib = s;
                while (ia < ea && ib < e)
                {
                    int a = sym_data[ia], b = sym_data[ib];
                    if (a == b)
                    {
                        tri += double(w_ij * sym_w[ia] * sym_w[ib]);
                        ++ia;
                        ++ib;
                    }
                    else if (a < b)
                    {
                        ++ia;
                    }
                    else
                    {
                        ++ib;
                    }
                }
            }
            coef[i] = float(tri / denom);
        }
        return coef;
    }

    // annie::tune_update_k_window with the phase-1 search on Faiss's graph: the (update_k,
    // window_size) whose median phase-1 NDC / label is closest to target_ratio.
    inline std::pair<int, int> tune_update_k_window(const Graph &graph, const float *queries, size_t qsize, size_t dim, const std::vector<int> &labels, int k, double target_ratio = 0.20, int uk_min = 1, int uk_max = 100, int ws_min = 1, int ws_max = 20, int max_coord_iters = 20, int max_bin_iters = 50, double tol = 1e-2)
    {
        using annie::RatioStats;
        target_ratio = std::max(0.0, target_ratio);
        std::vector<int> ids(qsize);
        std::iota(ids.begin(), ids.end(), 0);
        std::mt19937 rng(42);
        std::shuffle(ids.begin(), ids.end(), rng);
        ids.resize(std::min((size_t)10000, qsize));
        const size_t m = ids.size();
        std::map<std::pair<int, int>, RatioStats> eval_cache;
        const std::vector<float> no_coefficients;

        auto evaluate_stats = [&](int uk, int ws) -> RatioStats
        {
            uk = std::max(uk, 1);
            ws = std::max(ws, 1);
            auto key = std::make_pair(uk, ws);
            auto it = eval_cache.find(key);
            if (it != eval_cache.end())
                return it->second;
            std::vector<int> phase1(m);
#pragma omp parallel for
            for (int t = 0; t < (int)m; ++t)
            {
                annie::SearchStats stats;
                search(graph, queries + dim * (size_t)ids[t], k, uk, ws, k, no_coefficients, [](const std::vector<double> &) { return 0; }, &stats, nullptr, true);
                phase1[t] = stats.phase1_ndc;
            }
            std::vector<double> ratios;
            ratios.reserve(m);
            for (size_t t = 0; t < m; ++t)
            {
                double lab = (double)labels[ids[t]];
                if (lab > 0.0)
                    ratios.push_back((double)phase1[t] / lab);
            }
            RatioStats s;
            s.n = ratios.size();
            if (s.n > 0)
            {
                size_t mid = s.n / 2;
                std::nth_element(ratios.begin(), ratios.begin() + mid, ratios.end());
                s.median = ratios[mid];
                double mean = std::accumulate(ratios.begin(), ratios.end(), 0.0) / (double)s.n;
                double var = 0.0;
                for (double v : ratios)
                    var += (v - mean) * (v - mean);
                s.stdev = std::sqrt(var / (double)s.n);
            }
            std::cerr << "  [tune] update_k=" << std::setw(3) << uk << "  window_size=" << std::setw(3) << ws << "  median=" << std::fixed << std::setprecision(4) << s.median << "  stdev=" << s.stdev << "  n=" << s.n << "\n";
            eval_cache[key] = s;
            return s;
        };

        auto is_better = [&](double err_a, double std_a, int w_a, int uk_a, double err_b, double std_b, int w_b, int uk_b) -> bool
        {
            bool acc_a = err_a <= tol, acc_b = err_b <= tol;
            if (acc_a != acc_b)
                return acc_a;
            if (acc_a)
            {
                if (std::fabs(std_a - std_b) > 1e-12)
                    return std_a < std_b;
            }
            else
            {
                if (std::fabs(err_a - err_b) > 1e-12)
                    return err_a < err_b;
            }
            if (w_a != w_b)
                return w_a < w_b;
            return uk_a < uk_b;
        };

        int best_uk = std::max(uk_min, 1), best_ws = std::max(ws_min, 1);
        RatioStats best_stats;
        double best_err = std::numeric_limits<double>::infinity();
        auto relax_global = [&](int uk, int w, const RatioStats &st)
        {
            double err = std::fabs(st.median - target_ratio);
            if (is_better(err, st.stdev, w, uk, best_err, best_stats.stdev, best_ws, best_uk))
            {
                best_uk = uk;
                best_ws = w;
                best_stats = st;
                best_err = err;
            }
        };
        auto probe_window = [&](int w) -> bool
        {
            int l = std::max(uk_min, 1), r = std::max(uk_max, l);
            RatioStats sl = evaluate_stats(l, w);
            if (sl.median >= target_ratio)
            {
                relax_global(l, w, sl);
                return true;
            }
            RatioStats sr = evaluate_stats(r, w);
            if (sr.median <= target_ratio)
            {
                relax_global(r, w, sr);
                return false;
            }
            int b_uk = l;
            RatioStats b_st = sl;
            double b_err = std::fabs(sl.median - target_ratio);
            auto relax_inner = [&](int uk, const RatioStats &st)
            {
                double err = std::fabs(st.median - target_ratio);
                if (err < b_err - 1e-12 || (std::fabs(err - b_err) <= 1e-12 && (st.stdev < b_st.stdev - 1e-12 || (std::fabs(st.stdev - b_st.stdev) <= 1e-12 && uk < b_uk))))
                {
                    b_uk = uk;
                    b_st = st;
                    b_err = err;
                }
            };
            relax_inner(r, sr);
            for (int it = 0; it < max_bin_iters && r > l + 1 && b_err > tol; ++it)
            {
                int mid = l + (r - l) / 2;
                RatioStats sm = evaluate_stats(mid, w);
                relax_inner(mid, sm);
                if (sm.median < target_ratio)
                    l = mid;
                else
                    r = mid;
            }
            relax_global(b_uk, w, b_st);
            return false;
        };
        int w_lo = std::max(ws_min, 1), w_hi = std::max(ws_max, w_lo);
        int probe_budget = std::max(1, max_coord_iters);
        if (w_hi - w_lo + 1 <= probe_budget)
        {
            for (int w = w_lo; w <= w_hi; ++w)
                if (probe_window(w))
                    break;
        }
        else
        {
            std::set<int> seen;
            for (int s = 0; s < probe_budget; ++s)
            {
                int w = (probe_budget == 1) ? w_lo : w_lo + (int)std::llround((double)(w_hi - w_lo) * s / (probe_budget - 1));
                if (!seen.insert(w).second)
                    continue;
                if (probe_window(w))
                    break;
            }
        }
        std::cerr << "Best update_k=" << best_uk << " window_size=" << best_ws << " median_ratio=" << std::fixed << std::setprecision(4) << best_stats.median << " (target " << target_ratio << ")\n";
        return {best_uk, best_ws};
    }
} // namespace annie_faiss
