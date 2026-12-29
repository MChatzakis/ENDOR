#pragma once
// Reads one dataset's base vectors, and its query splits with their ground truth,
// from <data root>/<dataset>/, as scripts/dataset_organizer.py and the quick-test write them:
//   base.<size>.fvecs
//   <stem>.<size>.fvecs                                    queries of the default workload
//   <l2.|innprod.><stem>.groundtruth.<size>.k5000.ivecs     their 5000 nearest neighbours
// A query type is "<split>-<workload>", e.g. "tuning-default". The stem of the learning
// split is "learn", of the testing split (the official queries) "query", and of the
// tuning and validation splits their own name. Generated workloads, such as "testing-hard"
// (scripts/query_generator.py), live in generated/ and carry the workload
// instead of a size: generated/<stem>.<workload>.fvecs and
// generated/<l2.|innprod.><stem>.<workload>.groundtruth.k5000.ivecs.
// A run reads the first eligible rows of every split except testing, which uses a fixed
// pseudo-random sample. query_rows excludes vectors already in earlier preparation splits.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>
#include <unordered_map>
#include <vector>

class ENDORDataLoader
{
public:
    // Rows of one .fvecs or .ivecs file, stored one after another.
    template <class T>
    struct Vectors
    {
        std::vector<T> values;
        int count = 0, dimension = 0;
    };
    // The base file mapped into memory, shared by every scorer of a runner. Rows
    // keep their .fvecs headers; operator[] gives only a row's coordinates.
    struct MappedBase
    {
        int count = 0, dimension = 0;
        size_t bytes = 0;
        void *mapping = MAP_FAILED;
        ~MappedBase()
        {
            if (mapping != MAP_FAILED)
                munmap(mapping, bytes);
        }
        const float *operator[](size_t row) const
        {
            if (row >= size_t(count))
                throw std::out_of_range("base vector id");
            return static_cast<const float *>(mapping) + row * (dimension + 1) + 1;
        }
    };

    // Exact overlap lookup, shared only by the split loaders of one invocation. Hashes
    // narrow the lookup; byte comparisons resolve collisions and preserve split policy.
    struct QueryOverlapCache
    {
        struct Entry
        {
            std::string identity;
            std::shared_ptr<MappedBase> vectors;
            std::unordered_multimap<uint64_t, int> rows;
        };
        std::map<std::string, Entry> files;
    };
    static uint64_t vector_hash(const float *vector, size_t bytes)
    {
        uint64_t hash = 14695981039346656037ULL;
        const auto *data = reinterpret_cast<const unsigned char *>(vector);
        for (size_t i = 0; i < bytes; ++i)
        {
            hash ^= data[i];
            hash *= 1099511628211ULL;
        }
        return hash;
    }

    // `metric` must be the dataset's own (dataset_metric); runners pass ENDOROptions::metric.
    ENDORDataLoader(const std::string &data_root, const std::string &dataset, const std::string &metric, std::shared_ptr<QueryOverlapCache> overlap = std::make_shared<QueryOverlapCache>()) : overlap_(std::move(overlap)), directory_(data_root + "/" + dataset + "/"), dataset_(dataset)
    {
        if (metric != dataset_metric(dataset))
            throw std::runtime_error(dataset + " is searched by " + dataset_metric(dataset) + ", not " + metric);
        groundtruth_prefix_ = metric == "L2" ? "l2." : "innprod.";
    }
    // The metric a dataset is searched by: "L2" or "inner-product".
    static std::string dataset_metric(const std::string &dataset) { return info(dataset).metric; }

    // File paths, also for the programs besides the runners that read the same files.
    std::string base_vectors_path() const { return directory_ + "base." + info(dataset_).base + ".fvecs"; }

    std::string query_vectors_path(const std::string &query_type) const
    {
        auto [stem, workload] = split_query_type(query_type);
        if (workload == "default")
            return directory_ + stem + "." + split_size(query_type) + ".fvecs";
        return directory_ + "generated/" + stem + "." + workload + ".fvecs";
    }

    std::string groundtruth_path(const std::string &query_type) const
    {
        auto [stem, workload] = split_query_type(query_type);
        if (workload == "default")
            return directory_ + groundtruth_prefix_ + stem + ".groundtruth." + split_size(query_type) + ".k5000.ivecs";
        return directory_ + "generated/" + groundtruth_prefix_ + stem + "." + workload + ".groundtruth.k5000.ivecs";
    }

    std::shared_ptr<MappedBase> map_base_vectors() const { return map_vectors(base_vectors_path()); }
    static std::shared_ptr<MappedBase> map_vectors(const std::string &path)
    {
        auto base = std::make_shared<MappedBase>();
        read_shape(path, base->count, base->dimension);
        base->bytes = size_t(base->count) * (base->dimension + 1) * sizeof(float);
        int file = open(path.c_str(), O_RDONLY);
        if (file < 0)
            throw std::runtime_error("Cannot open " + path);
        base->mapping = mmap(nullptr, base->bytes, PROT_READ, MAP_PRIVATE, file, 0);
        close(file);
        if (base->mapping == MAP_FAILED)
            throw std::runtime_error("Cannot map " + path);
        for (int row = 0; row < base->count; ++row)
        {
            int dimension;
            memcpy(&dimension, (*base)[row] - 1, sizeof(dimension));
            if (dimension != base->dimension)
                throw std::runtime_error("Inconsistent row dimension in " + path);
        }
        return base;
    }

    Vectors<float> load_base_vectors() const { return read_vectors<float>(base_vectors_path(), 0); }

    // The rows of a query type that a run of `count` queries reads, in file order: the first
    // `count` eligible rows, or for testing those with the smallest splitmix64(row).
    // Cross-split duplicates are excluded before sampling. The original row IDs stay intact.
    std::vector<int> query_rows(const std::string &query_type, int count) const
    {
        int available, dimension;
        read_shape(query_vectors_path(query_type), available, dimension);
        if (count < 1 || count > available)
            throw std::runtime_error("Requested " + std::to_string(count) + " queries from " + query_type + ", which has " + std::to_string(available));
        std::vector<int> rows;
        const bool testing = query_type.rfind("testing-", 0) == 0;
        const auto split = query_type.substr(0, query_type.find('-'));
        if (split != "learning")
        {
            // Earlier preparation splits take priority: learning, tuning, validation,
            // then testing. Compare entire files, independent of a method's query count.
            auto queries = read_vectors<float>(query_vectors_path(query_type), 0);
            const size_t bytes = size_t(dimension) * sizeof(float);
            std::vector<bool> excluded(available, false);
            std::vector<uint64_t> hashes(available);
            for (int i = 0; i < available; ++i)
                hashes[i] = vector_hash(queries.values.data() + size_t(i) * dimension, bytes);
            for (const auto &prep_split : {"learning-default", "tuning-default", "validation-default"})
            {
                if (query_type == prep_split)
                    break;
                const auto path = query_vectors_path(prep_split);
                struct stat status;
                if (stat(path.c_str(), &status) != 0)
                    throw std::runtime_error("Cannot stat " + path);
                const auto identity = std::to_string(status.st_dev) + ":" + std::to_string(status.st_ino) + ":" + std::to_string(status.st_size) + ":" + std::to_string(status.st_mtim.tv_sec) + ":" + std::to_string(status.st_mtim.tv_nsec) + ":" + std::to_string(status.st_ctim.tv_sec) + ":" + std::to_string(status.st_ctim.tv_nsec);
                auto &entry = overlap_->files[path];
                if (entry.identity != identity)
                {
                    QueryOverlapCache::Entry fresh;
                    fresh.vectors = map_vectors(path);
                    if (fresh.vectors->dimension != dimension)
                        throw std::runtime_error("Query dimension mismatch in " + path);
                    for (int i = 0; i < fresh.vectors->count; ++i)
                        fresh.rows.emplace(vector_hash((*fresh.vectors)[i], bytes), i);
                    fresh.identity = identity;
                    entry = std::move(fresh);
                }
                if (entry.vectors->dimension != dimension)
                    throw std::runtime_error("Query dimension mismatch in " + path);
                for (int i = 0; i < available; ++i)
                {
                    auto candidates = entry.rows.equal_range(hashes[i]);
                    for (auto it = candidates.first; !excluded[i] && it != candidates.second; ++it)
                        excluded[i] = !std::memcmp(queries.values.data() + size_t(i) * dimension, (*entry.vectors)[it->second], bytes);
                }
            }
            for (int i = 0; i < available; ++i)
                if (!excluded[i])
                    rows.push_back(i);
            if (rows.size() != size_t(available))
                std::cout << "Excluded " << available - rows.size() << " overlapping queries from " << query_type << '\n';
            if (rows.empty())
                throw std::runtime_error("No uncontaminated queries in " + query_type);
            if (rows.size() < size_t(count))
            {
                std::cout << "Using " << rows.size() << " instead of " << count << " queries from " << query_type << '\n';
                count = int(rows.size());
            }
            if (testing)
                std::sort(rows.begin(), rows.end(), [](int a, int b) { return splitmix64(a) < splitmix64(b); });
        }
        else
        {
            rows.resize(available);
            std::iota(rows.begin(), rows.end(), 0);
        }
        rows.resize(count);
        std::sort(rows.begin(), rows.end());
        return rows;
    }
    // Those rows of a query type's queries, and of their ground truth.
    Vectors<float> load_query_vectors(const std::string &query_type, const std::vector<int> &rows) const { return read_rows<float>(query_vectors_path(query_type), rows); }
    Vectors<int> load_groundtruth(const std::string &query_type, const std::vector<int> &rows) const { return read_rows<int>(groundtruth_path(query_type), rows); }

private:
    std::shared_ptr<QueryOverlapCache> overlap_;
    std::string directory_; // <data root>/<dataset>/
    std::string dataset_;
    std::string groundtruth_prefix_; // "l2." or "innprod."

    // Every dataset of the benchmark: the sizes in its base and testing file names, as
    // dataset_organizer.py writes them, and the metric it is searched by. Its learning,
    // tuning and validation files are learn.80K, tuning.1K and validation.1K on every one.
    // The ten benchmark datasets, plus GLOVE10K for the quick-test.
    struct Dataset
    {
        const char *base, *testing, *metric;
    };
    static const Dataset &info(const std::string &dataset)
    {
        static const std::map<std::string, Dataset> table = {
            // dataset      base       testing  metric
            {"DEEP10M", {"10M", "10K", "L2"}}, {"DEEP50M", {"50M", "10K", "L2"}}, {"DEEP100M", {"100M", "10K", "L2"}}, {"GIST1M", {"1M", "1K", "L2"}}, {"GLOVE1M", {"1183514", "10K", "inner-product"}}, {"GLOVE10K", {"10K", "10K", "inner-product"}}, {"T2I10M", {"10M", "10K", "inner-product"}}, {"T2I50M", {"50M", "10K", "inner-product"}}, {"T2I100M", {"100M", "10K", "inner-product"}}, {"UCASELAW7M", {"7M", "1K", "L2"}}, {"MSMARCO8M", {"8841823", "6980", "inner-product"}},
        };
        auto entry = table.find(dataset);
        if (entry == table.end())
            throw std::runtime_error("Unsupported dataset: " + dataset);
        return entry->second;
    }

    // The file name stem and the workload of "<split>-<workload>".
    static std::pair<std::string, std::string> split_query_type(const std::string &query_type)
    {
        size_t dash = query_type.find('-');
        std::string split = query_type.substr(0, dash);
        std::string workload = dash == std::string::npos ? "" : query_type.substr(dash + 1);
        if (workload.empty())
            throw std::runtime_error("Query type must be <split>-<workload>: " + query_type);
        if (split == "learning")
            return {"learn", workload};
        if (split == "testing")
            return {"query", workload};
        if (split == "tuning" || split == "validation")
            return {split, workload};
        throw std::runtime_error("Unknown split in query type: " + query_type);
    }

    // The size in the file names of a default-workload split.
    std::string split_size(const std::string &query_type) const
    {
        std::string split = query_type.substr(0, query_type.find('-'));
        return split == "learning" ? "80K" : split == "testing" ? info(dataset_).testing : "1K";
    }

    // The row count and dimension of a .fvecs/.ivecs file, from its header and size.
    static void read_shape(const std::string &path, int &count, int &dimension)
    {
        std::ifstream file(path, std::ios::binary);
        struct stat info;
        if (!file.read(reinterpret_cast<char *>(&dimension), sizeof(dimension)) || dimension <= 0 || dimension >= 1000000 || stat(path.c_str(), &info) != 0)
            throw std::runtime_error("Cannot read the shape of " + path);
        size_t row_bytes = (size_t(dimension) + 1) * 4;
        size_t rows = info.st_size / row_bytes;
        if (info.st_size % row_bytes || rows == 0 || rows > size_t(std::numeric_limits<int>::max()))
            throw std::runtime_error("Invalid file size: " + path);
        count = int(rows);
    }

    // A fixed pseudo-random 64-bit value per row (SplitMix64), for the testing sample.
    static uint64_t splitmix64(uint64_t x)
    {
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    }

    // The given rows of a .fvecs/.ivecs file, in that order.
    template <class T>
    static Vectors<T> read_rows(const std::string &path, const std::vector<int> &rows)
    {
        std::cout << "Loading " << path << std::endl;
        Vectors<T> vectors;
        int available;
        read_shape(path, available, vectors.dimension);
        vectors.count = int(rows.size());
        vectors.values.resize(rows.size() * vectors.dimension);
        const size_t row_bytes = sizeof(int) + size_t(vectors.dimension) * sizeof(T);
        std::ifstream file(path, std::ios::binary);
        for (size_t i = 0; i < rows.size(); ++i)
        {
            int dimension;
            if (rows[i] < 0 || rows[i] >= available || !file.seekg(rows[i] * row_bytes) || !file.read(reinterpret_cast<char *>(&dimension), sizeof(dimension)) || dimension != vectors.dimension || !file.read(reinterpret_cast<char *>(vectors.values.data() + i * dimension), dimension * sizeof(T)))
                throw std::runtime_error("Missing or inconsistent row " + std::to_string(rows[i]) + " in " + path);
        }
        return vectors;
    }

    // The first `limit` rows of a .fvecs/.ivecs file (all rows when limit is 0).
    template <class T>
    static Vectors<T> read_vectors(const std::string &path, int limit)
    {
        std::cout << "Loading " << path << std::endl;
        Vectors<T> vectors;
        read_shape(path, vectors.count, vectors.dimension);
        if (limit > 0 && limit < vectors.count)
            vectors.count = limit;
        vectors.values.resize(size_t(vectors.count) * vectors.dimension);
        std::ifstream file(path, std::ios::binary);
        for (int row = 0; row < vectors.count; ++row)
        {
            int dimension;
            if (!file.read(reinterpret_cast<char *>(&dimension), sizeof(dimension)) || dimension != vectors.dimension || !file.read(reinterpret_cast<char *>(vectors.values.data() + size_t(row) * dimension), dimension * sizeof(T)))
                throw std::runtime_error("Truncated or inconsistent row in " + path);
        }
        return vectors;
    }
};
