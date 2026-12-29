#pragma once

// Online LIRA query execution: the probing model and the partition search of LIRA_largescale.py,
// for a model directory written by train_model() in endor_lira_train.hpp.
//
//   centroids.fbin       int32 n, int32 d, then n x d float32: the k-means centroids
//   scaler.bin           int32 n, then n float64 means and n float64 scales (StandardScaler)
//   mlp.bin              MLP_2_Input's six Linear layers, each int32 out, int32 in,
//                        out x in float32 weights, out float32 biases
//   partition_ids.ivecs  one row per partition: the global ids of its vectors
//   partitions.faiss     the partitions' inner faiss indexes, serialised back to back
//   meta.txt             "key value" lines (metric, inner index, training settings)

#include <faiss/Index.h>
#include <faiss/IndexHNSW.h>
#include <faiss/impl/HNSW.h>
#include <faiss/index_io.h>
#include <faiss/utils/distances.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace lira {

using idx_t = faiss::idx_t;

inline FILE *open_file(const std::string &path) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    return f;
}

template <typename T>
void read_exact(FILE *f, T *out, size_t count, const std::string &path) {
    if (fread(out, sizeof(T), count, f) != count) throw std::runtime_error("truncated " + path);
}

inline int read_int(FILE *f, const std::string &path) {
    int v = 0;
    read_exact(f, &v, 1, path);
    return v;
}

// One torch.nn.Linear: y = W x + b, with W stored out x in as torch does.
struct Linear {
    int in = 0, out = 0;
    std::vector<float> weight, bias;

    void read(FILE *f, const std::string &path) {
        out = read_int(f, path);
        in = read_int(f, path);
        weight.resize((size_t)out * in);
        bias.resize(out);
        read_exact(f, weight.data(), weight.size(), path);
        read_exact(f, bias.data(), bias.size(), path);
    }

    void forward(const float *x, float *y, bool relu) const {
        for (int o = 0; o < out; o++) {
            float v = bias[o] + faiss::fvec_inner_product(weight.data() + (size_t)o * in, x, in);
            y[o] = relu ? std::max(v, 0.0f) : v;
        }
    }
};

// Per-thread buffers, so a query allocates nothing once they have grown.
struct Workspace {
    std::vector<float> dist, h1, cat, f1, probs, D;
    std::vector<idx_t> I;
    std::vector<int> probe;
    std::vector<std::pair<float, idx_t>> candidates;
    std::unordered_set<idx_t> seen;
};

struct SearchStats {
    int nprobe = 0;     // partitions searched
    long dists = 0;     // database vectors compared: partition sizes (flat) or HNSW distance computations
    double model_us = 0, search_us = 0;
};

class Model {
   public:
    int nbkt = 0, d = 0;
    faiss::MetricType metric = faiss::METRIC_L2;
    bool hnsw = false;
    int ef_search = 128;
    std::map<std::string, std::string> meta;

    explicit Model(const std::string &dir) {
        read_meta(dir + "/meta.txt");
        metric = meta.at("metric") == "inner-product" ? faiss::METRIC_INNER_PRODUCT : faiss::METRIC_L2;
        hnsw = meta.at("inner") == "hnsw";
        if (hnsw) ef_search = std::stoi(meta.at("ef_search"));

        std::string path = dir + "/centroids.fbin";
        FILE *f = open_file(path);
        nbkt = read_int(f, path);
        d = read_int(f, path);
        centroids_.resize((size_t)nbkt * d);
        read_exact(f, centroids_.data(), centroids_.size(), path);
        fclose(f);

        path = dir + "/scaler.bin";
        f = open_file(path);
        if (read_int(f, path) != nbkt) throw std::runtime_error(path + " does not match the centroids");
        mean_.resize(nbkt);
        scale_.resize(nbkt);
        read_exact(f, mean_.data(), nbkt, path);
        read_exact(f, scale_.data(), nbkt, path);
        fclose(f);

        path = dir + "/mlp.bin";
        f = open_file(path);
        for (Linear *layer : {&dist1_, &dist2_, &vec1_, &vec2_, &fc1_, &fc2_}) layer->read(f, path);
        fclose(f);
        if (dist1_.in != nbkt || dist2_.in != dist1_.out || vec1_.in != d || vec2_.in != vec1_.out ||
            fc1_.in != dist2_.out + vec2_.out || fc2_.in != fc1_.out || fc2_.out != nbkt)
            throw std::runtime_error(path + " does not match the centroids");

        path = dir + "/partition_ids.ivecs";
        f = open_file(path);
        partition_ids_.resize(nbkt);
        std::vector<int> row;
        for (int b = 0; b < nbkt; b++) {
            row.resize(read_int(f, path));
            read_exact(f, row.data(), row.size(), path);
            partition_ids_[b].assign(row.begin(), row.end());
        }
        fclose(f);

        path = dir + "/partitions.faiss";
        f = open_file(path);
        for (int b = 0; b < nbkt; b++) {
            partitions_.emplace_back(faiss::read_index(f));
            if (partitions_.back()->ntotal != (idx_t)partition_ids_[b].size() || partitions_.back()->d != d)
                throw std::runtime_error(path + ": partition " + std::to_string(b) + " does not match its ids");
        }
        fclose(f);
    }

    // Probing probabilities for one query (into ws.probs): MLP_2_Input on the scaled centroid
    // distances and the query vector.
    void probabilities(const float *q, Workspace &ws) const {
        ws.dist.resize(nbkt);
        ws.h1.resize(std::max(dist1_.out, vec1_.out));
        ws.cat.resize(fc1_.in);
        ws.f1.resize(fc1_.out);
        ws.probs.resize(nbkt);
        faiss::fvec_L2sqr_ny(ws.dist.data(), q, centroids_.data(), d, nbkt);
        for (int b = 0; b < nbkt; b++) {
            // utils.get_dist_cid: float32 Euclidean distance. StandardScaler.transform: X -= mean_,
            // then X /= scale_, each rounded back to float32.
            float centered = (float)((double)std::sqrt(ws.dist[b]) - mean_[b]);
            ws.dist[b] = (float)((double)centered / scale_[b]);
        }
        dist1_.forward(ws.dist.data(), ws.h1.data(), true);
        dist2_.forward(ws.h1.data(), ws.cat.data(), true);
        vec1_.forward(q, ws.h1.data(), true);
        vec2_.forward(ws.h1.data(), ws.cat.data() + dist2_.out, true);
        fc1_.forward(ws.cat.data(), ws.f1.data(), true);
        fc2_.forward(ws.f1.data(), ws.probs.data(), false);
        for (float &p : ws.probs) p = 1.0f / (1.0f + std::exp(-p));
    }

    const faiss::Index &partition(int b) const { return *partitions_[b]; }
    idx_t global_id(int b, idx_t local) const { return partition_ids_[b][local]; }

   private:
    std::vector<float> centroids_;
    std::vector<double> mean_, scale_;
    Linear dist1_, dist2_, vec1_, vec2_, fc1_, fc2_;  // distance_net, vector_net, fc
    std::vector<std::unique_ptr<faiss::Index>> partitions_;
    std::vector<std::vector<idx_t>> partition_ids_;

    void read_meta(const std::string &path) {
        std::ifstream in(path);
        if (!in) throw std::runtime_error("cannot open " + path);
        std::string key, value;
        while (in >> key >> value) meta[key] = value;
    }
};

// One LIRA query: probe every partition whose probability exceeds threshold (the rule of
// LIRA's query_tuning), search each with its inner index, and merge the per-partition top-k
// into the global top-k, keeping one copy of vectors stored in two partitions. Returns at most
// k ids; none if no partition clears the threshold. HNSW distance counts come from the global
// faiss::hnsw_stats, so they are only right with one search thread.
inline std::vector<idx_t> search(const Model &m, const float *q, int k, float threshold, Workspace &ws,
                                 SearchStats *stats) {
    using clock = std::chrono::steady_clock;
    auto t0 = clock::now();
    m.probabilities(q, ws);
    auto t1 = clock::now();

    ws.probe.clear();
    for (int b = 0; b < m.nbkt; b++)
        if (ws.probs[b] > threshold) ws.probe.push_back(b);
    // Order does not change the result; most likely partitions first.
    std::sort(ws.probe.begin(), ws.probe.end(), [&](int a, int b) { return ws.probs[a] > ws.probs[b]; });

    const bool ip = m.metric == faiss::METRIC_INNER_PRODUCT;
    ws.D.resize(k);
    ws.I.resize(k);
    ws.candidates.clear();
    faiss::SearchParametersHNSW hnsw_params;
    hnsw_params.efSearch = m.ef_search;
    stats->nprobe = (int)ws.probe.size();
    stats->dists = 0;
    for (int b : ws.probe) {
        const faiss::Index &index = m.partition(b);
        if (index.ntotal == 0) continue;
        if (m.hnsw) {
            size_t before = faiss::hnsw_stats.ndis;
            index.search(1, q, k, ws.D.data(), ws.I.data(), &hnsw_params);
            stats->dists += (long)(faiss::hnsw_stats.ndis - before);
        } else {
            index.search(1, q, k, ws.D.data(), ws.I.data());
            stats->dists += index.ntotal;
        }
        for (int j = 0; j < k; j++)
            if (ws.I[j] >= 0) ws.candidates.emplace_back(ip ? -ws.D[j] : ws.D[j], m.global_id(b, ws.I[j]));
    }
    std::sort(ws.candidates.begin(), ws.candidates.end());
    std::vector<idx_t> ids;
    ws.seen.clear();
    for (const auto &c : ws.candidates) {
        if ((int)ids.size() == k) break;
        if (ws.seen.insert(c.second).second) ids.push_back(c.second);
    }
    auto t2 = clock::now();
    stats->model_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    stats->search_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
    return ids;
}

}  // namespace lira
