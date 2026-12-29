#pragma once
// LIRA's offline pipeline, in this process: Endor's port of lira_e2e.py build, which ran
// LIRA_largescale.py's steps in Python subprocesses until 2026-11-16 (the scripts and upstream's
// model_probing.py and utils.py are at commit 34166b39). It repeats the script's operations in
// the same order:
//   prepare_partitions(), once for every k (the shared step "partition_inputs"):
//     1. the k-means sample: the first `sample_size` rows of np.random.RandomState(43)'s
//        permutation of the base (np.random.seed(43), then np.random.choice without replacement);
//     2. k-means on it, with faiss.Kmeans(d, nlist, niter=20)'s settings, and each base vector's
//        nearest centroid: its partition;
//     3. the learning queries' distances to the centroids (utils.get_dist_cid), standardized by a
//        StandardScaler fitted on them.
//   train_model(), for each k (the step "model"):
//     4. the labels: the partitions that hold each learning query's k nearest neighbours;
//     5. the probing model (model_probing.py's MLP_2_Input), created after torch.manual_seed(43),
//        as importing utils.py seeds it, and trained as model_train trains it: binary cross-entropy
//        and Adam, on batches in order;
//     6. each base vector's redundant partition (add_redundancy), from the model's probabilities
//        on batches of 1M base vectors, each standardized by a StandardScaler of its own;
//     7. one flat inner index per partition (its own vectors, then its redundant copies, each by
//        row), and the files src/lira.h reads.
// Given the same k-means, the files are the script's, bit for bit, apart from the timings in
// meta.txt: numpy's and scikit-learn's arithmetic is ported in src/endor/endor_numpy.hpp, and
// PyTorch's Adam in src/endor/endor_torch.hpp. The k-means is the shared Faiss's (1.15), where the
// script ran faiss-cpu 1.9.0: on large samples their distances can differ in the last bit, which
// can move a point between two equally near centroids.
#include "../../endor/endor_numpy.hpp"
#include "../../endor/endor_torch.hpp"
#include <faiss/Clustering.h>
#include <faiss/IndexFlat.h>
#include <faiss/index_io.h>

namespace lira_endor
{
    constexpr int kSeed = 43;                     // utils.py's seed, of numpy, PyTorch and random
    constexpr int64_t kSearchBatch = 1 << 20;     // base vectors per search: whole 4096-query blocks
    constexpr int64_t kRedundancyBatch = 1000000; // LIRA_largescale.py's batch_redundancy
    constexpr int64_t kSortChunk = 100000;        // lira_e2e.py's SORT_CHUNK

    // Binary arrays: an int32 row count and width before float32 rows, or raw values.
    inline void write_rows(const endor::fs::path &path, const float *values, int rows, int width)
    {
        std::ofstream out(path, std::ios::binary);
        int header[2] = {rows, width};
        out.write(reinterpret_cast<const char *>(header), sizeof(header));
        out.write(reinterpret_cast<const char *>(values), sizeof(float) * size_t(rows) * width);
        endor::require(bool(out), "Cannot write " + path.string());
    }
    inline std::vector<float> read_rows(const endor::fs::path &path, int rows, int width)
    {
        std::ifstream in(path, std::ios::binary);
        int header[2] = {0, 0};
        in.read(reinterpret_cast<char *>(header), sizeof(header));
        endor::require(bool(in) && header[0] == rows && header[1] == width, path.string() + " does not match this run");
        std::vector<float> values(size_t(rows) * width);
        in.read(reinterpret_cast<char *>(values.data()), sizeof(float) * values.size());
        endor::require(bool(in), "Truncated " + path.string());
        return values;
    }
    // scaler.bin: int32 width, then the float64 means and scales.
    inline void write_scaler(const endor::fs::path &path, const endor::ENDORStandardScaler &scaler)
    {
        std::ofstream out(path, std::ios::binary);
        const int width = int(scaler.mean.size());
        out.write(reinterpret_cast<const char *>(&width), sizeof(width));
        out.write(reinterpret_cast<const char *>(scaler.mean.data()), sizeof(double) * width);
        out.write(reinterpret_cast<const char *>(scaler.scale.data()), sizeof(double) * width);
        endor::require(bool(out), "Cannot write " + path.string());
    }

    // Steps 1-3, into `directory`: centroids.fbin and scaler.bin (as src/lira.h reads them),
    // assignment.bin (each base vector's partition, int64) and query_distances.bin (the learning
    // queries' scaled distances). Faiss, its BLAS and the numpy work run on `threads`.
    inline void prepare_partitions(const ENDORDataLoader::MappedBase &base, const endor::ENDORQueries &learning, int partitions, int sample_size, int threads, const endor::fs::path &directory)
    {
        const int n = base.count, d = base.dimension;
        endor::require(partitions <= sample_size && sample_size <= n, "The k-means sample must cover the partition count and fit in the base");
        endor::ENDORPreparationThreads preparation_threads(threads);
        // Faiss's matrix products run on libtorch's BLAS (see CMakeLists.txt), at these threads.
        endor::ENDORTorchThreads blas_threads(threads);
        endor::fs::create_directories(directory);
        const auto order = endor::numpy_random_state_permutation(n, kSeed);
        std::vector<float> sample(size_t(sample_size) * d);
        for (int i = 0; i < sample_size; ++i)
            std::copy(base[order[i]], base[order[i]] + d, sample.data() + size_t(i) * d);
        faiss::ClusteringParameters settings;
        settings.niter = 20;
        settings.verbose = true;
        faiss::Clustering clustering(d, partitions, settings);
        faiss::IndexFlatL2 centroids(d);
        clustering.train(sample_size, sample.data(), centroids);
        std::cout << std::endl;
        write_rows(directory / "centroids.fbin", clustering.centroids.data(), partitions, d);

        // Each base vector's partition, searched in batches of whole 4096-vector blocks, so that
        // Faiss computes the distances as in one search of the whole base.
        std::vector<int64_t> assignment(n);
        std::vector<float> rows, nearest;
        for (int64_t start = 0; start < n; start += kSearchBatch)
        {
            const int64_t count = std::min<int64_t>(kSearchBatch, n - start);
            rows.resize(size_t(count) * d);
            nearest.resize(count);
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < count; ++i)
                std::copy(base[start + i], base[start + i] + d, rows.data() + size_t(i) * d);
            centroids.search(count, rows.data(), 1, nearest.data(), assignment.data() + start);
        }
        std::ofstream out(directory / "assignment.bin", std::ios::binary);
        out.write(reinterpret_cast<const char *>(assignment.data()), sizeof(int64_t) * assignment.size());
        endor::require(bool(out), "Cannot write LIRA's partition assignment");

        // The learning queries' scaled distances to the centroids: the probing model's input.
        std::vector<float> distances(size_t(learning.count) * partitions);
        endor::numpy_centroid_distances(learning.count, [&](int64_t i) { return learning.query(int(i)); }, clustering.centroids.data(), partitions, d, distances.data());
        endor::ENDORStandardScaler scaler;
        scaler.fit(distances.data(), learning.count, partitions);
        scaler.transform(distances.data(), learning.count);
        write_rows(directory / "query_distances.bin", distances.data(), learning.count, partitions);
        write_scaler(directory / "scaler.bin", scaler);
    }

    // model_probing.py's MLP_2_Input: the distances through two layers to 64, the vector through
    // two layers to 64, both through two more to one probability per partition.
    struct ProbingModelImpl : torch::nn::Module
    {
        // In the order MLP_2_Input creates them, so that they draw the same initial weights.
        torch::nn::Linear distance1, distance2, vector1, vector2, fc1, fc2;

        ProbingModelImpl(int partitions, int dimension) : distance1(register_module("distance1", torch::nn::Linear(partitions, 128))), distance2(register_module("distance2", torch::nn::Linear(128, 64))), vector1(register_module("vector1", torch::nn::Linear(dimension, 128))), vector2(register_module("vector2", torch::nn::Linear(128, 64))), fc1(register_module("fc1", torch::nn::Linear(64 + 64, 128))), fc2(register_module("fc2", torch::nn::Linear(128, partitions))) {}

        torch::Tensor forward(const torch::Tensor &distances, const torch::Tensor &vectors)
        {
            const auto distance_embedding = torch::relu(distance2(torch::relu(distance1(distances))));
            const auto vector_embedding = torch::relu(vector2(torch::relu(vector1(vectors))));
            return torch::sigmoid(fc2(torch::relu(fc1(torch::cat({distance_embedding, vector_embedding}, 1)))));
        }
    };
    TORCH_MODULE(ProbingModel);

    // Rows [start, end) of a tensor as a new one, as a DataLoader batch stacks them.
    inline torch::Tensor rows_of(const torch::Tensor &tensor, int64_t start, int64_t end) { return tensor.slice(0, start, end).clone(); }

    // Steps 4-7 for one k, from prepare_partitions()'s `inputs`, into the model directory
    // `directory`. The settings are LIRA_* in METHOD_SETTINGS; `sample_size` is only recorded.
    inline void train_model(const ENDORDataLoader::MappedBase &base, const std::string &metric, const endor::ENDORQueries &learning, int k, int partitions, int sample_size, int epochs, int batch_size, const std::string &learning_rate_text, int threads, const endor::fs::path &inputs, const endor::fs::path &directory)
    {
        using clock = endor::ENDORClock;
        const int64_t n = base.count;
        const int d = base.dimension, queries = learning.count;
        const double learning_rate = endor::parse_real(learning_rate_text);
        endor::require(epochs >= 0 && batch_size > 0 && learning_rate > 0 && k <= learning.groundtruth_depth, "Invalid LIRA training settings");
        endor::ENDORPreparationThreads preparation_threads(threads);
        endor::ENDORTorchThreads torch_threads(threads);
        endor::fs::create_directories(directory);
        std::map<std::string, double> seconds;
        auto start = clock::now();

        // The prepared inputs.
        const auto centroids = read_rows(inputs / "centroids.fbin", partitions, d);
        std::vector<int64_t> assignment(n);
        {
            std::ifstream in(inputs / "assignment.bin", std::ios::binary);
            in.read(reinterpret_cast<char *>(assignment.data()), sizeof(int64_t) * assignment.size());
            endor::require(bool(in) && in.peek() == EOF, "LIRA's partition assignment does not match the base");
        }
        auto query_distances = read_rows(inputs / "query_distances.bin", queries, partitions);
        seconds["sample_kmeans_s"] = endor::seconds_since(start);

        // 4. The labels, and the training tensors.
        auto labels = torch::zeros({queries, partitions});
        for (int i = 0; i < queries; ++i)
            for (int j = 0; j < k; ++j)
                labels.data_ptr<float>()[size_t(i) * partitions + assignment[learning.groundtruth_of(i)[j]]] = 1;
        const auto distances = torch::from_blob(query_distances.data(), {queries, partitions}).clone();
        const auto vectors = torch::from_blob(const_cast<float *>(learning.vectors.data()), {queries, d}).clone();
        query_distances = {};

        // 5. The probing model.
        start = clock::now();
        torch::manual_seed(kSeed);
        ProbingModel model(partitions, d);
        endor::ENDORAdam adam(model->parameters(), learning_rate);
        double loss = std::numeric_limits<double>::quiet_NaN();
        const int64_t batches = (queries + batch_size - 1) / batch_size;
        for (int epoch = 0; epoch < epochs; ++epoch)
        {
            model->train();
            double total = 0;
            for (int64_t b = 0; b < batches; ++b)
            {
                const int64_t first = b * batch_size, last = std::min<int64_t>(queries, first + batch_size);
                model->zero_grad(true);
                const auto batch_loss = torch::binary_cross_entropy(model->forward(rows_of(distances, first, last), rows_of(vectors, first, last)), rows_of(labels, first, last));
                batch_loss.backward();
                adam.step();
                total += batch_loss.item<double>();
            }
            loss = total / double(batches);
            std::printf("epoch %d: train loss %.6f\n", epoch, loss);
            std::fflush(stdout);
        }
        seconds["train_s"] = endor::seconds_since(start);

        // 6. One redundant partition per base vector, or -1: its most probable partition if that
        // is not its own, else its second if at least two score above 0.5; none if none does.
        start = clock::now();
        model->eval();
        std::vector<int64_t> extra(n, -1);
        for (int64_t first = 0; first < n; first += kRedundancyBatch)
        {
            const int64_t count = std::min<int64_t>(kRedundancyBatch, n - first);
            auto batch_vectors = torch::empty({count, d});
            float *vector_values = batch_vectors.data_ptr<float>();
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < count; ++i)
                std::copy(base[first + i], base[first + i] + d, vector_values + size_t(i) * d);
            // As upstream, the batch's distances are standardized by a scaler fitted on them.
            auto batch_distances = torch::empty({count, partitions});
            float *distance_values = batch_distances.data_ptr<float>();
            endor::numpy_centroid_distances(count, [&](int64_t i) { return vector_values + size_t(i) * d; }, centroids.data(), partitions, d, distance_values);
            endor::ENDORStandardScaler batch_scaler;
            batch_scaler.fit(distance_values, count, partitions);
            batch_scaler.transform(distance_values, count);
            torch::Tensor scores;
            {
                torch::NoGradGuard no_grad;
                std::vector<torch::Tensor> outputs;
                for (int64_t row = 0; row < count; row += batch_size)
                    outputs.push_back(model->forward(rows_of(batch_distances, row, std::min(count, row + batch_size)), rows_of(batch_vectors, row, std::min(count, row + batch_size))));
                scores = torch::cat(outputs);
            }
            const auto effective = (scores > 0.5).sum(1);
            const int64_t *effective_counts = effective.data_ptr<int64_t>();
            for (int64_t chunk = 0; chunk < count; chunk += kSortChunk)
            {
                const auto top2 = torch::argsort(scores.slice(0, chunk, std::min(count, chunk + kSortChunk)), 1, true).slice(1, 0, 2).contiguous();
                const int64_t *best = top2.data_ptr<int64_t>();
                for (int64_t i = 0; i < top2.size(0); ++i)
                {
                    const int64_t row = chunk + i, own = assignment[first + row];
                    const int64_t chosen = best[2 * i] != own ? best[2 * i] : effective_counts[row] >= 2 ? best[2 * i + 1] : -1;
                    extra[first + row] = effective_counts[row] == 0 ? -1 : chosen;
                }
            }
            std::cout << "redundancy: " << first + count << "/" << n << std::endl;
        }
        seconds["redundancy_s"] = endor::seconds_since(start);

        // 7. The inner indexes: each partition's own vectors by row, then its redundant copies by row.
        start = clock::now();
        std::vector<std::vector<int>> members(partitions);
        for (int64_t i = 0; i < n; ++i)
            members[assignment[i]].push_back(int(i));
        int64_t copies = 0;
        for (int64_t i = 0; i < n; ++i)
            if (extra[i] >= 0)
            {
                members[extra[i]].push_back(int(i));
                ++copies;
            }
        FILE *indexes = std::fopen((directory / "partitions.faiss").c_str(), "wb");
        endor::require(indexes != nullptr, "Cannot write LIRA's partitions");
        std::ofstream ids(directory / "partition_ids.ivecs", std::ios::binary);
        std::vector<float> rows;
        size_t smallest = SIZE_MAX, largest = 0;
        for (int b = 0; b < partitions; ++b)
        {
            const auto &member = members[b];
            std::unique_ptr<faiss::IndexFlat> inner;
            if (metric == "inner-product")
                inner = std::make_unique<faiss::IndexFlatIP>(d);
            else
                inner = std::make_unique<faiss::IndexFlatL2>(d);
            if (!member.empty())
            {
                rows.resize(member.size() * d);
                for (size_t j = 0; j < member.size(); ++j)
                    std::copy(base[member[j]], base[member[j]] + d, rows.data() + j * d);
                inner->add(int64_t(member.size()), rows.data());
            }
            faiss::write_index(inner.get(), indexes);
            const int size = int(member.size());
            ids.write(reinterpret_cast<const char *>(&size), sizeof(size));
            ids.write(reinterpret_cast<const char *>(member.data()), sizeof(int) * member.size());
            smallest = std::min(smallest, member.size());
            largest = std::max(largest, member.size());
        }
        endor::require(std::fclose(indexes) == 0 && bool(ids), "Cannot write LIRA's partitions");
        ids.close();
        seconds["inner_indexes_s"] = endor::seconds_since(start);

        // The model for the search: the centroids and the training scaler as prepared, and the
        // probing model's six layers, each int32 out, int32 in, the weights and the biases.
        endor::fs::copy_file(inputs / "centroids.fbin", directory / "centroids.fbin");
        endor::fs::copy_file(inputs / "scaler.bin", directory / "scaler.bin");
        {
            std::ofstream out(directory / "mlp.bin", std::ios::binary);
            for (const auto &layer : {model->distance1, model->distance2, model->vector1, model->vector2, model->fc1, model->fc2})
            {
                const int shape[2] = {int(layer->weight.size(0)), int(layer->weight.size(1))};
                out.write(reinterpret_cast<const char *>(shape), sizeof(shape));
                const auto weight = layer->weight.detach().contiguous(), bias = layer->bias.detach().contiguous();
                out.write(reinterpret_cast<const char *>(weight.data_ptr<float>()), sizeof(float) * weight.numel());
                out.write(reinterpret_cast<const char *>(bias.data_ptr<float>()), sizeof(float) * bias.numel());
            }
            endor::require(bool(out), "Cannot write LIRA's probing model");
        }
        // Written last, so that its presence marks a complete model directory.
        char loss_text[64], timing[64];
        std::snprintf(loss_text, sizeof(loss_text), "%.6f", loss);
        std::ofstream meta(directory / "meta.txt");
        meta << "metric " << metric << "\ninner flat\nk " << k << "\nnbkt " << partitions << "\nn " << n << "\nd " << d << "\nkmeans_sample " << sample_size << "\ntrain_queries " << queries << "\nepochs " << epochs << "\nbatch_size " << batch_size << "\nlr " << learning_rate_text << "\nseed " << kSeed << "\nfinal_train_loss " << loss_text << "\nredundant_copies " << copies << "\nmin_partition " << smallest << "\nmax_partition " << largest << "\n";
        for (const char *name : {"sample_kmeans_s", "train_s", "redundancy_s", "inner_indexes_s"})
        {
            std::snprintf(timing, sizeof(timing), "%.1f", seconds[name]);
            meta << name << " " << timing << "\n";
        }
        endor::require(bool(meta), "Cannot write LIRA's model description");
        std::cout << copies << " redundant copies, partitions of " << smallest << "-" << largest << " vectors -> " << directory.string() << std::endl;
    }
} // namespace lira_endor
