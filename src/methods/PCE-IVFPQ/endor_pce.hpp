#pragma once
// PCE-IVFPQ (Zheng et al., "Learned Probing Cardinality Estimation for High-Dimensional
// Approximate NN Search", ICDE 2023) on the shared IVF index.
//
// How PCE stops: before scanning anything, its network PCE-Net predicts how many of the nearest
// lists a query must scan to find all its k nearest neighbours, from the query, k and its
// distances to the nearest centroids. The search scans that many lists times a scaling factor,
// tuned per recall target (as the authors' experiment script does).
//
// The authors' Python files named here are in OurModel/ at commit 34166b39 (see README.md).
//
// PCE-Net is the authors' model (nprobe_estimator/model/Nprobe_Estimator.py), trained as
// their trainer trains it by train_net() (endor_pce_train.hpp, on libtorch, in this process). Each
// query runs it here, in C++. The model directory train_net() writes:
//   meta.txt            "key value" lines: dim, subspaces, kernel, distance_features, ...
//   normalization.bin   int32 width, then width float64 means and width float64 standard
//                       deviations, one per input: the query's dimensions, k, then the distance
//                       features (data_info in the authors' dataPreprocess.py)
//   pce_net.bin         the query encoder's convolution (int32 kernel, kernel float32 weights,
//                       one float32 bias), then eight torch Linear layers, each int32 out,
//                       int32 in, out x in float32 weights and out float32 biases: the query
//                       encoder's two, the distance encoder's two, the k encoder's one and the
//                       decoder's three
//   reference.bin       int32 rows, int32 width, then rows of raw inputs (k, the distance
//                       features, the query) and libtorch's prediction, for the check
//
// fit_model() goes through these steps on the learning queries, written to this run's work directory:
//   1. training.bin: one training row per learning query (train_net()'s input);
//   2. model: PCE-Net, trained by train_net().
#include "../../endor/endor_adaptive_ivf.hpp"
#include "../../endor/endor_tuning.hpp"
#include "endor_pce_train.hpp"
#include <random>

namespace pce
{
    // The distance features: the distances to the 20 nearest centroids, then the distances to the
    // 30th, 40th, ..., 100th nearest divided by the nearest one (estimator_predict in
    // IndexIVF.py: dist_mat[:, :20] and dist_mat[:, 29:100:10] / dist_mat[:, 0]).
    constexpr int distance_feature_count = 28;

    // The distance features of a query, from its ranked centroids. The authors use Euclidean
    // distances (not squared), as here on L2. On inner product, the shared IVF ranks centroids by
    // inner product, so a distance here is the lifted one, sqrt(|q|^2 + M^2 - 2 q.c), as in LAET's
    // features: it ranks the centroids in the same order. Ranks beyond nlist (small test fixtures)
    // take the farthest centroid.
    inline void distance_features(const endor::ENDORIVFSearch &scan, const endor::ENDORFeatureDistances &lift, float *out)
    {
        int nlist = int(scan.coarse.size());
        auto distance = [&](int rank) { return std::sqrt(lift.distance(scan.coarse[std::min(rank, nlist) - 1])); };
        double first = distance(1);
        for (int rank = 1; rank <= 20; ++rank)
            out[rank - 1] = float(distance(rank));
        for (int i = 0; i < 8; ++i)
            out[20 + i] = float(distance(30 + 10 * i) / (first + 1e-10));
    }

    inline FILE *open_file(const endor::fs::path &path)
    {
        FILE *file = fopen(path.c_str(), "rb");
        endor::require(file != nullptr, "Cannot open " + path.string());
        return file;
    }
    template <class T>
    void read_exact(FILE *file, T *out, size_t count, const endor::fs::path &path)
    {
        endor::require(fread(out, sizeof(T), count, file) == count, "Truncated " + path.string());
    }
    inline int read_int(FILE *file, const endor::fs::path &path)
    {
        int value = 0;
        read_exact(file, &value, 1, path);
        return value;
    }

    // PyTorch's LeakyReLU, with its default negative slope.
    inline float leaky(float x) { return x > 0 ? x : 0.01f * x; }

    // One torch.nn.Linear, y = W x + b, with W stored out x in as torch stores it.
    struct Linear
    {
        int in = 0, out = 0;
        std::vector<float> weight, bias;
        void read(FILE *file, const endor::fs::path &path)
        {
            out = read_int(file, path);
            in = read_int(file, path);
            endor::require(in > 0 && out > 0, "Invalid layer in " + path.string());
            weight.resize(size_t(out) * in);
            bias.resize(out);
            read_exact(file, weight.data(), weight.size(), path);
            read_exact(file, bias.data(), bias.size(), path);
        }
        // The layer, then LeakyReLU unless `activate` is false.
        void forward(const float *x, float *y, bool activate = true) const
        {
            for (int o = 0; o < out; ++o)
            {
                float value = bias[o] + faiss::fvec_inner_product(weight.data() + size_t(o) * in, x, in);
                y[o] = activate ? leaky(value) : value;
            }
        }
    };

    // Per-thread buffers, so a prediction allocates nothing once they have grown.
    struct Workspace
    {
        std::vector<float> query, pooled, hidden, hidden2, embedding;
    };

    // PCE-Net (ProbeEstimator): a query encoder, a k encoder and a distance encoder, whose outputs a
    // decoder turns into the number of lists to scan.
    class Net
    {
    public:
        int d = 0, subspaces = 0, kernel = 0;
        std::map<std::string, std::string> meta;

        explicit Net(const endor::fs::path &directory)
        {
            std::ifstream meta_file(directory / "meta.txt");
            endor::require(bool(meta_file), "Cannot open " + (directory / "meta.txt").string());
            std::string key, value;
            while (meta_file >> key >> value)
                meta[key] = value;
            d = std::stoi(meta.at("dim"));
            subspaces = std::stoi(meta.at("subspaces"));
            endor::require(std::stoi(meta.at("distance_features")) == distance_feature_count, "PCE-Net feature count mismatch");

            endor::fs::path path = directory / "normalization.bin";
            FILE *file = open_file(path);
            int width = read_int(file, path);
            endor::require(width == d + 1 + distance_feature_count, path.string() + " does not match the model");
            std::vector<double> means(width), deviations(width);
            read_exact(file, means.data(), width, path);
            read_exact(file, deviations.data(), width, path);
            fclose(file);
            // Normalized in float32, as numpy normalizes the float32 training features.
            for (int i = 0; i < width; ++i)
            {
                mean_.push_back(float(means[i]));
                deviation_.push_back(float(deviations[i]));
            }

            path = directory / "pce_net.bin";
            file = open_file(path);
            kernel = read_int(file, path);
            endor::require(kernel == std::stoi(meta.at("kernel")), path.string() + " does not match meta.txt");
            conv_weight_.resize(kernel);
            read_exact(file, conv_weight_.data(), kernel, path);
            read_exact(file, &conv_bias_, 1, path);
            for (Linear *layer : {&query1_, &query2_, &distance1_, &distance2_, &k1_, &decoder1_, &decoder2_, &decoder3_})
                layer->read(file, path);
            fclose(file);
            // The query encoder pools each sub-vector's convolution in pairs.
            int sub = d / subspaces;
            endor::require(d % subspaces == 0 && (sub - kernel + 1) % 2 == 0 && query1_.in == subspaces * (sub - kernel + 1) / 2 && query2_.in == query1_.out && distance1_.in == distance_feature_count && distance2_.in == distance1_.out && k1_.in == 1 && decoder1_.in == query2_.out + distance2_.out + k1_.out && decoder2_.in == decoder1_.out && decoder3_.in == decoder2_.out && decoder3_.out == 1, path.string() + " does not match meta.txt");
        }

        // PCE-Net's estimate of the lists to scan, for a query, k and the query's distance features.
        float predict(const float *query, int k, const float *features, Workspace &w) const
        {
            // The inputs, normalized as the training rows were.
            w.query.resize(d);
            for (int j = 0; j < d; ++j)
                w.query[j] = (query[j] - mean_[j]) / deviation_[j];
            float k_input = (float(k) - mean_[d]) / deviation_[d];
            float distances[distance_feature_count];
            for (int i = 0; i < distance_feature_count; ++i)
                distances[i] = (features[i] - mean_[d + 1 + i]) / deviation_[d + 1 + i];

            // Query encoder: each sub-vector goes through the convolution, average pooling of pairs and
            // LeakyReLU; the concatenation goes through two layers.
            int sub = d / subspaces, pairs = (sub - kernel + 1) / 2;
            w.pooled.resize(query1_.in);
            auto convolution = [&](int start)
            {
                float value = conv_bias_;
                for (int j = 0; j < kernel; ++j)
                    value += conv_weight_[j] * w.query[start + j];
                return value;
            };
            for (int s = 0; s < subspaces; ++s)
                for (int p = 0; p < pairs; ++p)
                {
                    int start = s * sub + 2 * p;
                    w.pooled[s * pairs + p] = leaky((convolution(start) + convolution(start + 1)) / 2);
                }
            w.hidden.resize(std::max({query1_.out, distance1_.out, decoder1_.out}));
            w.hidden2.resize(decoder2_.out);
            // The decoder's input: the query, distance and k embeddings, in that order.
            w.embedding.resize(decoder1_.in);
            query1_.forward(w.pooled.data(), w.hidden.data());
            query2_.forward(w.hidden.data(), w.embedding.data());
            // Distance encoder: two layers.
            distance1_.forward(distances, w.hidden.data());
            distance2_.forward(w.hidden.data(), w.embedding.data() + query2_.out);
            // k encoder: one layer.
            k1_.forward(&k_input, w.embedding.data() + query2_.out + distance2_.out);
            // Decoder: three layers, the last without activation.
            decoder1_.forward(w.embedding.data(), w.hidden.data());
            decoder2_.forward(w.hidden.data(), w.hidden2.data());
            float prediction;
            decoder3_.forward(w.hidden2.data(), &prediction, false);
            return prediction;
        }

    private:
        std::vector<float> mean_, deviation_;
        std::vector<float> conv_weight_;
        float conv_bias_ = 0;
        Linear query1_, query2_, distance1_, distance2_, k1_, decoder1_, decoder2_, decoder3_;
    };

    // PCE's search on the shared IVF index.
    class Engine
    {
        faiss::IndexIVFFlat &ivf;
        const Net &net;
        double max_norm2;

    public:
        int cap; // the most lists a search may scan
        Engine(faiss::IndexIVFFlat &ivf, const Net &net, double max_norm2, int cap) : ivf(ivf), net(net), max_norm2(max_norm2), cap(cap) {}

        // Offline ascending grid only: retain the same scan prefix and prediction for a
        // query/k. Counts remain the work of a complete search from scratch at that budget.
        struct TuningQuery
        {
            std::unique_ptr<endor::ENDORIVFSearch> scan;
            float prediction = 0;
            double previous_factor = 0;
            endor::ENDORResult result;
        };
        endor::ENDORResult tune(TuningQuery &state, const float *query, int k, double factor) const
        {
            endor::require(factor >= state.previous_factor, "PCE tuning factors must increase");
            state.previous_factor = factor;
            if (!state.scan)
            {
                state.scan = std::make_unique<endor::ENDORIVFSearch>(ivf, query, k);
                endor::ENDORFeatureDistances lift(query, ivf.d, max_norm2, state.scan->inner_product);
                float features[distance_feature_count];
                distance_features(*state.scan, lift, features);
                Workspace workspace;
                state.prediction = net.predict(query, k, features, workspace);
            }
            auto &scan = *state.scan;
            int budget = int(std::min(double(cap), std::ceil(std::max(1.0, double(state.prediction)) * factor)));
            int previous = scan.scanned;
            while (scan.scanned < cap && (scan.scanned < budget || filled(scan) < k))
                scan.scan();
            if (scan.scanned != previous || state.result.per_query_values.empty())
            {
                state.result = scan.result();
                state.result.per_query_values = {double(scan.scanned), double(state.prediction)};
            }
            return state.result;
        }

        // One query with a scaling factor. As the authors' search (search_mode 2 in
        // IndexIVF.py), it scans ceil(max(1, prediction) x factor) lists, at most the cap
        // (their pred_max), and goes on until the top-k is full. Its per-query values are the lists
        // scanned and the prediction.
        endor::ENDORResult search(const float *query, int k, double factor) const
        {
            thread_local Workspace workspace;
            endor::ENDORIVFSearch scan(ivf, query, k);
            endor::ENDORFeatureDistances lift(query, ivf.d, max_norm2, scan.inner_product);
            float features[distance_feature_count];
            distance_features(scan, lift, features);
            float prediction = net.predict(query, k, features, workspace);
            int budget = int(std::min(double(cap), std::ceil(std::max(1.0, double(prediction)) * factor)));
            while (scan.scanned < cap && (scan.scanned < budget || filled(scan) < k))
                scan.scan();
            endor::ENDORResult result = scan.result();
            result.per_query_values = {double(scan.scanned), double(prediction)};
            return result;
        }

    private:
        static int filled(const endor::ENDORIVFSearch &scan)
        {
            return int(std::count_if(scan.ids.begin(), scan.ids.end(), [](faiss::idx_t id) { return id >= 0; }));
        }
    };

    // The fitted PCE-Net and the rows it was trained on.
    struct Fitted
    {
        endor::fs::path rows;  // the training rows
        endor::fs::path model; // the model directory
        std::vector<endor::ENDORPreparationStep> steps;
    };

    // The trained PCE-Net, one for every k, as the paper trains one model with k as an input.
    inline Fitted fit_model(const endor::ENDOROptions &options, const endor::ENDORLoadedIndex<endor::ENDORIvfIndex> &ivf, const endor::ENDORQueries &learning, double max_norm2)
    {
        const auto &index = *ivf.index;
        // The paper draws each training query's k from 1 to 100, its largest k; here up to the
        // largest k of the run.
        int largest_k = *std::max_element(options.k_values.begin(), options.k_values.end());

        // One training row per learning query: its label, k, the distance features and the query.
        // The label is the fewest nearest lists that hold all its k nearest neighbours (the rank of
        // the farthest neighbour's list), from its ground truth: the authors' training target.
        endor::ENDORPreparation fitting(options, "PCE-IVFPQ", "training");
        fitting.steps = ivf.steps;
        auto rows_file = fitting.build("training.bin", [&](const endor::fs::path &path)
        {
            endor::require(learning.count > 1, "PCE-IVFPQ needs learning queries");
            const auto row_list = endor::ivf_row_lists(index);
            // Each query's k, drawn in order so the rows do not depend on the threads.
            std::mt19937 random(options.setting_int("PCE_SEED"));
            std::uniform_int_distribution<int> draw(1, largest_k);
            std::vector<int> ks(learning.count);
            for (int &k : ks)
                k = draw(random);
            const int width = 2 + distance_feature_count + learning.dimension;
            std::vector<float> rows(size_t(learning.count) * width);
            endor::ENDORPreparationThreads threads(options.build_threads);
#pragma omp parallel for schedule(dynamic, 64)
            for (int i = 0; i < learning.count; ++i)
            {
                endor::ENDORIVFSearch scan(*ivf.index, learning.query(i), ks[i]);
                endor::ENDORFeatureDistances lift(learning.query(i), learning.dimension, max_norm2, scan.inner_product);
                std::vector<int> rank(index.nlist);
                for (size_t r = 0; r < index.nlist; ++r)
                    rank[scan.lists[r]] = int(r);
                int label = 0;
                for (int j = 0; j < ks[i]; ++j)
                    label = std::max(label, 1 + rank[row_list[learning.groundtruth_of(i)[j]]]);
                float *row = rows.data() + size_t(i) * width;
                row[0] = float(label);
                row[1] = float(ks[i]);
                distance_features(scan, lift, row + 2);
                std::copy(learning.query(i), learning.query(i) + learning.dimension, row + 2 + distance_feature_count);
            }
            for (float value : rows)
                endor::require(std::isfinite(value), "Nonfinite PCE-IVFPQ training value");
            std::ofstream out(path, std::ios::binary);
            int header[2] = {learning.count, width};
            out.write(reinterpret_cast<const char *>(header), sizeof(header));
            out.write(reinterpret_cast<const char *>(rows.data()), rows.size() * sizeof(float));
            endor::require(bool(out), "Cannot write PCE-IVFPQ training rows");
        });

        // PCE-Net, trained as the authors' trainer trains it.
        auto model = fitting.build("model", [&](const endor::fs::path &path) { train_net(rows_file, learning.dimension, distance_feature_count, options.setting_int("PCE_SUBSPACES"), options.setting_int("PCE_EPOCHS"), options.setting_int("PCE_BATCH_SIZE"), options.setting("PCE_LEARNING_RATE"), options.setting_real("PCE_HOLDOUT"), options.setting_int("PCE_SEED"), options.build_threads, path); });
        return Fitted{rows_file, model, fitting.steps};
    }
} // namespace pce
