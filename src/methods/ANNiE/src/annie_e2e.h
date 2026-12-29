#pragma once

// End-to-end ANNiE: the pieces shared by training and online search.
//
// The online search is one best-first traversal of the base layer:
//   phase 1  runs until the turning point (searchBaseLayerRealAnnie's rule),
//   features the 22 ANNiE features plus the raw query feed a LightGBM model of
//            log(NDC needed to reach the recall target),
//   phase 2  continues the same traversal until that NDC budget is spent.
// Training labels, training features, and (update_k, window_size) tuning reuse
// the upstream searches, so the model sees the same quantities online.

#include <LightGBM/c_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "matrix.h"
#include "utils.h"
#include "hnswlib/hnswlib.h"

namespace annie {

using Graph = hnswlib::HierarchicalNSW<float>;
using hnswlib::tableint;
using Pair = std::pair<float, tableint>;
using ResultQueue = std::priority_queue<Pair>;
using CandidateQueue = std::priority_queue<Pair, std::vector<Pair>, Graph::CompareByFirst>;

constexpr int kNumFeatures = 22;
// searchBaseLayer4SteinerLabel gives up at this NDC; annie-train.py drops such rows.
constexpr int kLabelCap = 200000;
// do_bfs_bitset_4 keeps 16 64-bit words per BFS on the stack.
constexpr int kMaxNodeNum = 1024;

// Column order of generate_gbdt_feat.cpp's CSV, which annie-train.py reads.
inline const std::array<const char *, kNumFeatures> &feature_names() {
    static const std::array<const char *, kNumFeatures> names{
        "clustering_coef", "converge_dist", "converge_dist_ratio", "converge_dist_ratio10", "lid",
        "ndc", "hops",
        "reachable_all_hop1", "reachable_all_hop2", "reachable_all_hop3", "reachable_all_hop4",
        "dist_start", "converge_dist_1_to_start", "converge_dist_10", "converge_dist_10_to_start",
        "nn_avg", "nn_var", "nn_mid", "nn_25p", "nn_75p", "num_update_nnset", "converge_dist_furthest"};
    return names;
}

// ---- Features (ported from generate_gbdt_feat.cpp) ----

inline float compute_lid(const std::vector<float> &dists) {
    if (dists.size() < 2) return 0.0f;
    float d_k = *std::max_element(dists.begin(), dists.end());
    if (d_k == 0.0f) return 0.0f;
    const float eps = 1e-10f;
    float sum_log = 0.0f;
    for (float d : dists) {
        float ratio = d / (d_k + eps);
        sum_log += logf(ratio + eps);
    }
    float mean_log = sum_log / dists.size();
    if (mean_log == 0.0f) return 0.0f;
    return -1.0f / mean_log;
}

// Linear interpolation, matching numpy's default.
inline float percentile(std::vector<float> v, float p) {
    if (v.empty()) return 0.0f;
    std::sort(v.begin(), v.end());
    float idx = p / 100.0f * (v.size() - 1);
    int lo = (int)idx;
    int hi = lo + 1;
    if (hi >= (int)v.size()) return v.back();
    float frac = idx - lo;
    return v[lo] * (1.0f - frac) + v[hi] * frac;
}

// fc must hold a turning-point snapshot: converge_nn_* ordered farthest first,
// as searchBaseLayer4SteinerDelta0PredictionFeat leaves them.
inline std::array<float, kNumFeatures> feature_row(const FeatureCollector &fc, const std::vector<float> &coefs) {
    const auto &nn_dists = fc.converge_nn_dists;
    const auto &nn_ids = fc.converge_nn_ids;
    if (nn_dists.empty()) throw std::runtime_error("ANNiE: no neighbours recorded at the turning point");

    int n_nn = (int)nn_dists.size();
    float converge_dist = nn_dists[n_nn - 1];
    float converge_dist_furthest = nn_dists[0];
    float converge_dist_10 = nn_dists[std::max(0, n_nn - 10)];
    float dist_start = fc.dist_start;

    float converge_dist_ratio = (converge_dist > 0.0f) ? converge_dist_furthest / converge_dist : 0.0f;
    float converge_dist_ratio10 = (converge_dist > 0.0f) ? converge_dist_10 / converge_dist : 0.0f;
    float converge_dist_1_to_start = (dist_start > 0.0f) ? converge_dist / dist_start : 0.0f;
    float converge_dist_10_to_start = (dist_start > 0.0f) ? converge_dist_10 / dist_start : 0.0f;

    float lid = compute_lid(nn_dists);

    float nn_sum = 0.0f;
    for (float d : nn_dists) nn_sum += d;
    float nn_avg = nn_sum / n_nn;
    float nn_var = 0.0f;
    for (float d : nn_dists) nn_var += (d - nn_avg) * (d - nn_avg);
    nn_var /= n_nn;
    float nn_mid = percentile(nn_dists, 50.0f);
    float nn_25p = percentile(nn_dists, 75.0f);  // upstream names: nn_25p = percentile(75)
    float nn_75p = percentile(nn_dists, 25.0f);  //                 nn_75p = percentile(25)

    float clustering_coef = 0.0f;
    if (!nn_ids.empty() && !coefs.empty()) {
        float sum_cc = 0.0f;
        int valid = 0;
        for (int id : nn_ids) {
            if (id >= 0 && id < (int)coefs.size()) {
                sum_cc += coefs[id];
                ++valid;
            }
        }
        clustering_coef = valid > 0 ? sum_cc / valid : 0.0f;
    }

    // visited_all holds 4 per-hop counts per source; average the cumulative sums.
    const auto &va = fc.visited_all;
    float reach[4] = {0, 0, 0, 0};
    int nrows = (int)va.size() / 4;
    if (nrows > 0) {
        float col_sum[4] = {0, 0, 0, 0};
        for (int r = 0; r < nrows; r++) {
            int cum = 0;
            for (int c = 0; c < 4; c++) {
                cum += va[r * 4 + c];
                col_sum[c] += cum;
            }
        }
        for (int c = 0; c < 4; c++) reach[c] = col_sum[c] / nrows;
    }

    return {clustering_coef, converge_dist, converge_dist_ratio, converge_dist_ratio10, lid,
            (float)fc.converge_ndc, (float)fc.converge_hop,
            reach[0], reach[1], reach[2], reach[3],
            dist_start, converge_dist_1_to_start, converge_dist_10, converge_dist_10_to_start,
            nn_avg, nn_var, nn_mid, nn_25p, nn_75p, (float)fc.nnset_updates, converge_dist_furthest};
}

// Model input: features followed by the query, as annie-train.py's np.hstack((X, Q)).
inline std::vector<double> model_input(const std::array<float, kNumFeatures> &features, const float *q, size_t dim) {
    std::vector<double> row;
    row.reserve(kNumFeatures + dim);
    for (float f : features) row.push_back((double)f);
    for (size_t d = 0; d < dim; ++d) row.push_back((double)q[d]);
    return row;
}

// Training features: the upstream phase-1 search, stopped at the turning point.
inline std::array<float, kNumFeatures> training_features(const Graph &g, const float *q, int k, int update_k,
                                                        int window_size, int node_num,
                                                        const std::vector<float> &coefs) {
    FeatureCollector fc;
    g.searchKnnPlain4SteinerDelta0PredictionFeat(q, k, update_k, window_size, node_num, &fc);
    return feature_row(fc, coefs);
}

// NDC at which the upstream label search first holds ceil(recall * k) true neighbours (kLabelCap if never).
inline int qe_label(const Graph &g, const float *q, const int *gt, int k, float recall) {
    std::vector<size_t> gt_ids(gt, gt + k);
    int recall_num = (int)std::ceil(recall * k);
    return g.searchKnnPlain4steinerLable(const_cast<float *>(q), gt_ids, recall_num);
}

// ---- Online search ----

struct SearchStats {
    int ndc = 0;         // distance computations, including the entry point
    int phase1_ndc = 0;  // NDC at the turning point (0 if it was never reached)
    int budget = 0;      // predicted NDC budget (0 if the turning point was never reached)
    double feature_us = 0, predict_us = 0;
};

// The bit matrix of Graph::build_subgraph_bitset (edges among nodes, by position), using an
// open-addressing table instead of std::unordered_map: the map lookups dominate the online
// feature cost. verify checks the resulting features against the upstream helper.
inline Graph::BitGraph subgraph_bitset(const Graph &g, const std::vector<int> &nodes) {
    const int n = (int)nodes.size();
    int cap = 1;
    while (cap < 4 * n) cap <<= 1;
    thread_local std::vector<int> keys;
    thread_local std::vector<uint16_t> slots;
    keys.assign(cap, -1);
    slots.resize(cap);
    auto home = [cap](int id) { return (int)((uint32_t)id * 2654435761u) & (cap - 1); };
    for (int i = 0; i < n; ++i) {
        int h = home(nodes[i]);
        while (keys[h] != -1 && keys[h] != nodes[i]) h = (h + 1) & (cap - 1);
        if (keys[h] == -1) {
            keys[h] = nodes[i];
            slots[h] = (uint16_t)i;
        }
    }

    Graph::BitGraph bg(n);
    for (int i = 0; i < n; ++i) {
        int *data = (int *)g.get_linklist0(nodes[i]);
        size_t size = g.getListCount((hnswlib::linklistsizeint *)data);
        uint64_t *row = bg.row(i);
        for (size_t j = 1; j <= size; ++j) {
            int h = home(data[j]);
            while (keys[h] != -1 && keys[h] != data[j]) h = (h + 1) & (cap - 1);
            if (keys[h] != -1) row[slots[h] >> 6] |= 1ULL << (slots[h] & 63);
        }
    }
    return bg;
}

// Fills fc with the snapshot searchBaseLayer4SteinerDelta0PredictionFeat takes when it
// stops at the turning point. topk and frontier are copies, so the search can continue.
inline void collect_turning_point(const Graph &g, int ndc, ResultQueue topk, CandidateQueue frontier,
                                  int node_num, int k, FeatureCollector *fc) {
    fc->converge_ndc = ndc;
    fc->converge_hop = (int)fc->converge_hop_ids.size();
    while (!topk.empty()) {
        fc->converge_nn_dists.push_back(topk.top().first);
        fc->converge_nn_ids.push_back(topk.top().second);
        topk.pop();
    }

    std::vector<Pair> all;
    const size_t num_popped = fc->converge_hop_ids.size();
    all.reserve(num_popped + node_num);
    for (size_t i = 0; i < num_popped; ++i) all.emplace_back(fc->converge_hop_distances[i], fc->converge_hop_ids[i]);
    while (all.size() < node_num + num_popped && !frontier.empty()) {
        all.emplace_back(-frontier.top().first, frontier.top().second);
        frontier.pop();
    }
    std::sort(all.begin(), all.end());
    if ((int)all.size() > node_num) all.resize(node_num);
    for (const auto &p : all) {
        fc->candidates.push_back(p.second);
        fc->candidates_dists.push_back(p.first);
    }

    auto bg = subgraph_bitset(g, fc->candidates);
    g.do_bfs_bitset_4(bg, k, fc->visited_all);
}

// budget_fn(model input row) returns the NDC cap for phase 2. Returns the k results, nearest first.
// The traversal mirrors searchBaseLayerRealAnnie, which loads the budget from a file instead.
template <class BudgetFn>
std::vector<hnswlib::labeltype> search(const Graph &g, const float *q, size_t dim, int k, int update_k,
                                       int window_size, int node_num, const std::vector<float> &coefs,
                                       BudgetFn &&budget_fn, SearchStats *stats, FeatureCollector *fc_out = nullptr) {
    using clock = std::chrono::steady_clock;
    hnswlib::VisitedList *vl = g.visited_list_pool_->getFreeVisitedList();
    hnswlib::vl_type *visited = vl->mass;
    hnswlib::vl_type tag = vl->curV;

    FeatureCollector fc;
    int ndc = 1;
    std::priority_queue<float> topkk;
    ResultQueue topk;
    CandidateQueue candidates;

    int upper_count=0;
    const tableint ep = g.endor_entry(q,upper_count);
    ndc += upper_count;
    float dist = g.fstdistfunc_(q, g.getDataByInternalId(ep), g.dist_func_param_);
    candidates.emplace(-dist, ep);
    topk.emplace(dist, ep);
    topkk.emplace(dist);
    fc.dist_start = dist;
    visited[ep] = tag;

    bool predicted = false;
    int budget = 0;
    while (!candidates.empty()) {
        Pair cur = candidates.top();
        candidates.pop();
        if (!predicted) {
            fc.converge_hop_ids.push_back(cur.second);
            fc.converge_hop_distances.push_back(-cur.first);
        }

        int *data = (int *)g.get_linklist0(cur.second);
        size_t size = g.getListCount((hnswlib::linklistsizeint *)data);

        if (!predicted && g.reach_turning_point(topk, topkk.top(), fc.converge_hop_distances, k, window_size)) {
            predicted = true;
            stats->phase1_ndc = ndc;
            auto t0 = clock::now();
            collect_turning_point(g, ndc, topk, candidates, node_num, k, &fc);
            std::vector<double> row = model_input(feature_row(fc, coefs), q, dim);
            auto t1 = clock::now();
            budget = budget_fn(row);
            auto t2 = clock::now();
            stats->feature_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            stats->predict_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
            stats->budget = budget;
            if (ndc >= budget) break;
        }

        for (size_t j = 1; j <= size; j++) {
            int cand = data[j];
            if (visited[cand] == tag) continue;
            visited[cand] = tag;
            float d = g.fstdistfunc_(q, g.getDataByInternalId(cand), g.dist_func_param_);
            ++ndc;
            candidates.emplace(-d, cand);
            if ((int)topk.size() < k || d < topk.top().first) {
                topk.emplace(d, cand);
                if (!predicted) fc.nnset_updates++;
                if ((int)topk.size() > k) topk.pop();
            }
            if (!predicted && ((int)topkk.size() < update_k || d < topkk.top())) {
                topkk.emplace(d);
                if ((int)topkk.size() > update_k) topkk.pop();
            }
            if (predicted && ndc >= budget) break;
        }
        if (predicted && ndc >= budget) break;
    }
    g.visited_list_pool_->releaseVisitedList(vl);

    stats->ndc = ndc;
    std::vector<hnswlib::labeltype> ids(topk.size());
    for (size_t i = ids.size(); i-- > 0; topk.pop()) ids[i] = g.getExternalLabel(topk.top().second);
    if (fc_out) *fc_out = std::move(fc);
    return ids;
}

// annie-train.py writes exp(prediction) as float32 and search_real_annie truncates it to int.
inline int budget_from_log_ndc(double log_ndc) {
    float ndc = (float)std::exp(log_ndc);
    if (!(ndc < (float)INT_MAX)) return INT_MAX;
    return (int)ndc;
}

// LightGBM regressor of log(NDC), using the single-row fast path (configuration parsed once).
// Not thread-safe: use one instance per thread.
class Predictor {
  public:
    Predictor(const std::string &model_path, int num_columns) {
        int iterations = 0;
        if (LGBM_BoosterCreateFromModelfile(model_path.c_str(), &iterations, &booster_) != 0)
            throw std::runtime_error("cannot load LightGBM model " + model_path + ": " + LGBM_GetLastError());
        int model_columns = 0;
        LGBM_BoosterGetNumFeature(booster_, &model_columns);
        if (model_columns != num_columns)
            throw std::runtime_error("model " + model_path + " expects " + std::to_string(model_columns) +
                                     " columns, search provides " + std::to_string(num_columns));
        if (LGBM_BoosterPredictForMatSingleRowFastInit(booster_, C_API_PREDICT_NORMAL, 0, -1, C_API_DTYPE_FLOAT64,
                                                       num_columns, "num_threads=1", &fast_) != 0)
            throw std::runtime_error(std::string("LightGBM fast-predict setup failed: ") + LGBM_GetLastError());
    }
    Predictor(const Predictor &) = delete;
    Predictor &operator=(const Predictor &) = delete;
    ~Predictor() {
        if (fast_) LGBM_FastConfigFree(fast_);
        if (booster_) LGBM_BoosterFree(booster_);
    }

    double log_ndc(const std::vector<double> &row) const {
        int64_t len = 0;
        double out = 0;
        if (LGBM_BoosterPredictForMatSingleRowFast(fast_, row.data(), &len, &out) != 0 || len != 1)
            throw std::runtime_error(std::string("LightGBM prediction failed: ") + LGBM_GetLastError());
        return out;
    }

  private:
    BoosterHandle booster_ = nullptr;
    FastConfigHandle fast_ = nullptr;
};

// ---- Clustering coefficients (ported from calc_cluster_coef.py) ----

// Fagiolo's directed clustering coefficient on the symmetrised base layer A + A^T,
// indexed by internal id.
inline std::vector<float> clustering_coefficients(const Graph &g) {
    const int64_t n = (int64_t)g.cur_element_count;

    // Out-lists: sorted, deduplicated, without self-loops. Pass 1 counts, pass 2 fills.
    auto sorted_out_list = [&](int64_t i, std::vector<int> &buf) {
        int *data = (int *)g.get_linklist0((tableint)i);
        size_t size = g.getListCount((hnswlib::linklistsizeint *)data);
        buf.clear();
        for (size_t j = 1; j <= size; ++j)
            if (data[j] != -1 && data[j] != i) buf.push_back(data[j]);
        std::sort(buf.begin(), buf.end());
        buf.erase(std::unique(buf.begin(), buf.end()), buf.end());
    };
    std::vector<int64_t> out_ptr(n + 1, 0);
#pragma omp parallel
    {
        std::vector<int> buf;
#pragma omp for schedule(dynamic, 4096)
        for (int64_t i = 0; i < n; ++i) {
            sorted_out_list(i, buf);
            out_ptr[i + 1] = (int64_t)buf.size();
        }
    }
    for (int64_t i = 0; i < n; ++i) out_ptr[i + 1] += out_ptr[i];
    std::vector<int> out_cols(out_ptr[n]);
#pragma omp parallel
    {
        std::vector<int> buf;
#pragma omp for schedule(dynamic, 4096)
        for (int64_t i = 0; i < n; ++i) {
            sorted_out_list(i, buf);
            std::copy(buf.begin(), buf.end(), out_cols.begin() + out_ptr[i]);
        }
    }

    // In-lists: the transpose, sorted (unique because out-lists are).
    std::vector<int64_t> in_ptr(n + 1, 0);
    for (int v : out_cols) in_ptr[v + 1]++;
    for (int64_t i = 0; i < n; ++i) in_ptr[i + 1] += in_ptr[i];
    std::vector<int> in_cols(out_ptr[n]);
    {
        std::vector<int64_t> pos(in_ptr.begin(), in_ptr.end() - 1);
        for (int64_t i = 0; i < n; ++i)
            for (int64_t e = out_ptr[i]; e < out_ptr[i + 1]; ++e) in_cols[pos[out_cols[e]]++] = (int)i;
    }
#pragma omp parallel for schedule(dynamic, 4096)
    for (int64_t i = 0; i < n; ++i) std::sort(in_cols.begin() + in_ptr[i], in_cols.begin() + in_ptr[i + 1]);

    // Symmetrised lists (merge of out and in), weight 2 for reciprocal edges, 1 otherwise.
    // emit(neighbour, weight) is called in sorted neighbour order.
    auto merge = [&](int64_t i, auto &&emit) {
        int64_t ao = out_ptr[i], eo = out_ptr[i + 1], ai = in_ptr[i], ei = in_ptr[i + 1];
        while (ao < eo && ai < ei) {
            int o = out_cols[ao], iv = in_cols[ai];
            if (o == iv) {
                emit(o, 2);
                ++ao;
                ++ai;
            } else if (o < iv) {
                emit(o, 1);
                ++ao;
            } else {
                emit(iv, 1);
                ++ai;
            }
        }
        for (; ao < eo; ++ao) emit(out_cols[ao], 1);
        for (; ai < ei; ++ai) emit(in_cols[ai], 1);
    };
    std::vector<int64_t> sym_ptr(n + 1, 0);
#pragma omp parallel for schedule(dynamic, 4096)
    for (int64_t i = 0; i < n; ++i) {
        int64_t c = 0;
        merge(i, [&](int, int8_t) { ++c; });
        sym_ptr[i + 1] = c;
    }
    for (int64_t i = 0; i < n; ++i) sym_ptr[i + 1] += sym_ptr[i];
    std::vector<int> sym_data(sym_ptr[n]);
    std::vector<int8_t> sym_w(sym_ptr[n]);
#pragma omp parallel for schedule(dynamic, 4096)
    for (int64_t i = 0; i < n; ++i) {
        int64_t p = sym_ptr[i];
        merge(i, [&](int v, int8_t w) {
            sym_data[p] = v;
            sym_w[p] = w;
            ++p;
        });
    }

    std::vector<float> coef(n, 0.0f);
#pragma omp parallel for schedule(dynamic, 4096)
    for (int64_t i = 0; i < n; ++i) {
        int64_t s = sym_ptr[i], e = sym_ptr[i + 1];
        int64_t d_tot = 0, d_bi = 0;
        for (int64_t x = s; x < e; ++x) {
            d_tot += sym_w[x];
            if (sym_w[x] == 2) ++d_bi;
        }
        if (d_tot < 2) continue;
        double denom = 2.0 * (d_tot * (d_tot - 1) - 2 * d_bi);
        if (denom == 0.0) continue;
        double tri = 0.0;
        for (int64_t x = s; x < e; ++x) {
            int64_t j = sym_data[x], w_ij = sym_w[x];
            int64_t ia = sym_ptr[j], ea = sym_ptr[j + 1], ib = s;
            while (ia < ea && ib < e) {
                int a = sym_data[ia], b = sym_data[ib];
                if (a == b) {
                    tri += (double)(w_ij * sym_w[ia] * sym_w[ib]);
                    ++ia;
                    ++ib;
                } else if (a < b) {
                    ++ia;
                } else {
                    ++ib;
                }
            }
        }
        coef[i] = (float)(tri / denom);
    }
    return coef;
}

// ---- (update_k, window_size) tuning (ported from define_wk.cpp) ----

struct RatioStats {
    double median = 0.0;
    double stdev = 0.0;  // population std
    size_t n = 0;
};

// Picks the phase-1 parameters whose median (phase-1 NDC / label) is closest to target_ratio.
inline std::pair<int, int> tune_update_k_window(const Graph &g, const float *queries, size_t qsize, size_t dim,
                                                const std::vector<int> &labels, int k, double target_ratio = 0.20,
                                                int uk_min = 1, int uk_max = 100, int ws_min = 1, int ws_max = 20,
                                                int max_coord_iters = 20, int max_bin_iters = 50,
                                                double tol = 1e-2) {
    target_ratio = std::max(0.0, target_ratio);

    std::vector<int> ids(qsize);
    std::iota(ids.begin(), ids.end(), 0);
    std::mt19937 rng(42);
    std::shuffle(ids.begin(), ids.end(), rng);
    ids.resize(std::min((size_t)10000, qsize));
    const size_t m = ids.size();
    std::map<std::pair<int, int>, RatioStats> eval_cache;

    auto evaluate_stats = [&](int uk, int ws) -> RatioStats {
        uk = std::max(uk, 1);
        ws = std::max(ws, 1);
        auto key = std::make_pair(uk, ws);
        auto it = eval_cache.find(key);
        if (it != eval_cache.end()) return it->second;

        std::vector<FeatureCollector> features(m);
#pragma omp parallel for
        for (int t = 0; t < (int)m; ++t)
            g.searchKnnPlain4SteinerDelta0PredictionFeat(queries + dim * (size_t)ids[t], k, uk, ws, k, &features[t]);

        std::vector<double> ratios;
        ratios.reserve(m);
        for (size_t t = 0; t < m; ++t) {
            double lab = (double)labels[ids[t]];
            if (lab > 0.0) ratios.push_back((double)features[t].converge_ndc / lab);
        }
        RatioStats s;
        s.n = ratios.size();
        if (s.n > 0) {
            size_t mid = s.n / 2;
            std::nth_element(ratios.begin(), ratios.begin() + mid, ratios.end());
            s.median = ratios[mid];
            double mean = std::accumulate(ratios.begin(), ratios.end(), 0.0) / (double)s.n;
            double var = 0.0;
            for (double v : ratios) var += (v - mean) * (v - mean);
            s.stdev = std::sqrt(var / (double)s.n);
        }
        std::cerr << "  [tune] update_k=" << std::setw(3) << uk << "  window_size=" << std::setw(3) << ws
                  << "  median=" << std::fixed << std::setprecision(4) << s.median << "  stdev=" << s.stdev
                  << "  n=" << s.n << "\n";
        eval_cache[key] = s;
        return s;
    };

    auto is_better = [&](double err_a, double std_a, int w_a, int uk_a, double err_b, double std_b, int w_b,
                         int uk_b) -> bool {
        bool acc_a = err_a <= tol, acc_b = err_b <= tol;
        if (acc_a != acc_b) return acc_a;
        if (acc_a) {
            if (std::fabs(std_a - std_b) > 1e-12) return std_a < std_b;
        } else {
            if (std::fabs(err_a - err_b) > 1e-12) return err_a < err_b;
        }
        if (w_a != w_b) return w_a < w_b;
        return uk_a < uk_b;
    };

    int best_uk = std::max(uk_min, 1), best_ws = std::max(ws_min, 1);
    RatioStats best_stats;
    double best_err = std::numeric_limits<double>::infinity();
    auto relax_global = [&](int uk, int w, const RatioStats &st) {
        double err = std::fabs(st.median - target_ratio);
        if (is_better(err, st.stdev, w, uk, best_err, best_stats.stdev, best_ws, best_uk)) {
            best_uk = uk;
            best_ws = w;
            best_stats = st;
            best_err = err;
        }
    };

    // For one window size, binary-search update_k (the median ratio grows with it).
    // Returns whether update_k = uk_min already overshoots, so larger windows can be skipped.
    auto probe_window = [&](int w) -> bool {
        int l = std::max(uk_min, 1), r = std::max(uk_max, l);
        RatioStats sl = evaluate_stats(l, w);
        if (sl.median >= target_ratio) {
            relax_global(l, w, sl);
            return true;
        }
        RatioStats sr = evaluate_stats(r, w);
        if (sr.median <= target_ratio) {
            relax_global(r, w, sr);
            return false;
        }
        int b_uk = l;
        RatioStats b_st = sl;
        double b_err = std::fabs(sl.median - target_ratio);
        auto relax_inner = [&](int uk, const RatioStats &st) {
            double err = std::fabs(st.median - target_ratio);
            if (err < b_err - 1e-12 ||
                (std::fabs(err - b_err) <= 1e-12 &&
                 (st.stdev < b_st.stdev - 1e-12 || (std::fabs(st.stdev - b_st.stdev) <= 1e-12 && uk < b_uk)))) {
                b_uk = uk;
                b_st = st;
                b_err = err;
            }
        };
        relax_inner(r, sr);
        for (int it = 0; it < max_bin_iters && r > l + 1 && b_err > tol; ++it) {
            int mid = l + (r - l) / 2;
            RatioStats sm = evaluate_stats(mid, w);
            relax_inner(mid, sm);
            if (sm.median < target_ratio) l = mid;
            else r = mid;
        }
        relax_global(b_uk, w, b_st);
        return false;
    };

    int w_lo = std::max(ws_min, 1), w_hi = std::max(ws_max, w_lo);
    int probe_budget = std::max(1, max_coord_iters);
    if (w_hi - w_lo + 1 <= probe_budget) {
        for (int w = w_lo; w <= w_hi; ++w)
            if (probe_window(w)) break;
    } else {
        std::set<int> seen;
        for (int s = 0; s < probe_budget; ++s) {
            int w = (probe_budget == 1) ? w_lo
                                        : w_lo + (int)std::llround((double)(w_hi - w_lo) * s / (probe_budget - 1));
            if (!seen.insert(w).second) continue;
            if (probe_window(w)) break;
        }
    }
    std::cerr << "Best update_k=" << best_uk << " window_size=" << best_ws << " median_ratio=" << std::fixed
              << std::setprecision(4) << best_stats.median << " (target " << target_ratio << ")\n";
    return {best_uk, best_ws};
}

}  // namespace annie
