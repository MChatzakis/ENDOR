#pragma once
// DARTH+ in Endor: DARTH+ and DARTH+ with lower bounds, each on the shared Faiss
// HNSW graph or the shared IVF index. For every k a runner records DARTH+'s
// training traces of the learning queries, trains its LightGBM models on them here in
// C++, derives the prediction intervals of each target from the same traces, and then
// searches validation and testing queries one at a time. DARTH+ uses no tuning queries.
// Traces and searches are DARTH+'s own code, in faiss/.
//
// The four runners only choose a Variant and an IndexKind and call run(). DARTH+'s settings
// are DARTH_* in METHOD_SETTINGS (experiments/endor.conf); each sweep trains fresh models,
// sharing identical preparation between variants of the same index kind.
// The HNSW variants need the graph that REM-HNSW builds.
#include "../../endor/endor_ivf.hpp"
#include <LightGBM/c_api.h>
#include <cstring>
#include <faiss/IndexHNSW.h>
#include <faiss/impl/DeclarativeRecall.h>
#include <map>

namespace darth
{
    // plus stops on the regression model; plus_lower_bound also uses a lower-quantile model.
    enum class Variant
    {
        plus,
        plus_lower_bound
    };

    enum class IndexKind
    {
        hnsw,
        ivf
    };

    // Trace logging, in distance computations (DARTH_HNSW_LOGGING, DARTH_IVF_LOGGING): DARTH+
    // logs more often as recall grows, with one interval per recall band, given as
    // "from-recall to-recall every-N-distances" triples. Endor searches up to its efSearch and
    // IVF nprobe ceilings, so queries run far longer than in the paper (GloVe: about 240K HNSW
    // and 1.2M IVF distances), and the intervals are scaled up to keep traces at a few thousand
    // rows per query.
    // A dataset whose IVF lists are much longer (T2I100M, DEEP100M: ten times T2I10M's) has its own
    // IVF intervals, DARTH_IVF_LOGGING_<DATASET>, when the config sets them: with DARTH_IVF_LOGGING
    // its traces would not fit in memory for training.
    inline std::vector<faiss::AdaptiveLogInterval> logging(const endor::ENDOROptions &options, IndexKind kind)
    {
        const std::string own = "DARTH_IVF_LOGGING_" + options.dataset;
        std::string name = kind == IndexKind::hnsw ? "DARTH_HNSW_LOGGING" : options.settings.count(own) ? own : "DARTH_IVF_LOGGING";
        auto values = options.setting_list<double>(name);
        endor::require(!values.empty() && values.size() % 3 == 0, name + " must hold from/to/every triples");
        std::vector<faiss::AdaptiveLogInterval> bands;
        for (size_t i = 0; i < values.size(); i += 3)
            bands.push_back({values[i], values[i + 1], int(values[i + 2])});
        return bands;
    }

    inline std::string method_name(Variant variant, IndexKind kind) { return std::string(variant == Variant::plus ? "DARTH+" : "DARTH+LB") + (kind == IndexKind::hnsw ? "-HNSW" : "-IVF"); }

    inline const std::vector<std::string> &model_features(IndexKind kind) { return kind == IndexKind::hnsw ? faiss::darth_plus_hnsw_features : faiss::darth_plus_ivf_features; }

    // The shared index DARTH searches, loaded with DARTH's Faiss.
    struct Index
    {
        IndexKind kind;
        std::unique_ptr<faiss::IndexHNSWFlat> hnsw;
        std::unique_ptr<faiss::IndexIVFFlat> ivf;
        std::string identity;
        std::vector<endor::ENDORPreparationStep> steps;
    };

    // The shared Faiss HNSW graph, validated as src/endor/endor_faiss_hnsw.hpp does. As for every
    // runner, a missing graph is built by the index builder (src/endor/index_builder/, with the
    // shared Faiss), not by DARTH's Faiss, so it is the same whichever method needs it first.
    inline Index load_hnsw_index(const endor::ENDOROptions &options, const ENDORDataLoader::MappedBase &base)
    {
        endor::fs::path path = endor::fs::path(options.index_dir) / "faiss-hnsw" / options.dataset / ("M" + endor::to_text(options.M) + "_efC" + endor::to_text(options.ef_construction) + "_" + endor::metric_tag(options.metric) + ".index");
        bool existed = endor::build_index_once(path, [&](const endor::fs::path &temporary) { return endor::run_index_builder({"faiss-hnsw", options.data_dir, options.dataset, endor::to_text(options.M), endor::to_text(options.ef_construction)}, options.index_threads, temporary); });
        endor::ENDORPeakMemory load_memory;
        auto start = endor::ENDORClock::now();
        std::unique_ptr<faiss::Index> read(faiss::read_index(path.c_str()));
        auto *graph = dynamic_cast<faiss::IndexHNSWFlat *>(read.get());
        endor::require(graph && graph->d == base.dimension && graph->ntotal == base.count && graph->is_trained && graph->metric_type == endor::faiss_metric(options.metric) && graph->hnsw.nb_neighbors(0) == 2 * options.M && graph->hnsw.nb_neighbors(1) == options.M && graph->hnsw.efConstruction == options.ef_construction, "Shared Faiss HNSW configuration mismatch");

        auto *storage = dynamic_cast<faiss::IndexFlat *>(graph->storage);
        endor::require(storage && storage->ntotal == base.count && storage->metric_type == graph->metric_type, "Expected uncompressed HNSW storage");
        for (int row = 0; row < base.count; ++row)
            endor::require(!memcmp(storage->get_xb() + size_t(row) * base.dimension, base[row], base.dimension * sizeof(float)), "Faiss HNSW ID/vector mismatch");
        graph->hnsw.efSearch = options.ef_search;
        read.release();

        Index index{IndexKind::hnsw, std::unique_ptr<faiss::IndexHNSWFlat>(graph), {}, endor::file_hash(path), {}};
        index.steps = endor::index_steps(path, existed, endor::seconds_since(start), load_memory.stop());
        return index;
    }
    inline Index load_index(const endor::ENDOROptions &options, const ENDORDataLoader::MappedBase &base, IndexKind kind)
    {
        if (kind == IndexKind::hnsw)
            return load_hnsw_index(options, base);
        auto ivf = endor::load_ivf_index(options, base);
        return Index{IndexKind::ivf, {}, std::move(ivf.index), ivf.identity, ivf.steps};
    }

    // Record DARTH+'s training trace of the learning `queries` (a CSV file, one row per logged
    // search point) into `path`. Queries are searched in parallel.
    inline void record_learning_trace(const endor::ENDOROptions &options, Index &index, const endor::ENDORQueries &queries, int k, const endor::fs::path &path)
    {
        size_t n = queries.count;
        std::vector<float> distances(n * k);
        std::vector<faiss::idx_t> labels(n * k), groundtruth(n * k);
        for (size_t i = 0; i < n; ++i)
            for (int j = 0; j < k; ++j)
                groundtruth[i * k + j] = queries.groundtruth_of(i)[j];
        std::string file = path.string();
        faiss::DeclarativeRecallDataManager manager(distances.data(), labels.data(), groundtruth.data(), n, queries.dimension, k, queries.vectors.data(), file.data());
        endor::ENDORPreparationThreads threads(options.build_threads);
        const float *x = queries.vectors.data();
        manager.precompute_query_dimension_features();

        const double cutoff = options.setting_real("DARTH_CUTOFF_PERCENT");
        if (index.kind == IndexKind::hnsw)
        {
            faiss::DeclarativeRecallDataCollectorHNSW collector(&manager, logging(options, index.kind), cutoff);
            collector.init_log_file();
            index.hnsw->search_darth_plus_data_generation(n, x, k, distances.data(), labels.data(), &collector);
            collector.close_log_file();
        }
        else
        {
            faiss::DeclarativeRecallDataCollectorIVF collector(&manager, logging(options, index.kind), cutoff);
            index.ivf->darth_plus_generate_training_data(n, x, k, distances.data(), labels.data(), &collector);
        }
        endor::require(endor::fs::exists(path), "DARTH+ wrote no trace to " + file);
    }

    // The named columns of a trace, row by row.
    inline std::vector<double> read_columns(const endor::fs::path &path, const std::vector<std::string> &names, size_t &rows)
    {
        std::ifstream in(path);
        std::string line;
        endor::require(bool(std::getline(in, line)), "Empty trace " + path.string());
        std::vector<std::string> header;
        std::stringstream columns(line);
        for (std::string name; std::getline(columns, name, ',');)
            header.push_back(name);
        std::vector<int> wanted;
        for (const auto &name : names)
        {
            auto found = std::find(header.begin(), header.end(), name);
            endor::require(found != header.end(), "Trace " + path.string() + " has no column " + name);
            wanted.push_back(found - header.begin());
        }
        std::vector<double> values, row(header.size());
        rows = 0;
        while (std::getline(in, line))
        {
            const char *text = line.c_str();
            for (auto &value : row)
            {
                char *end;
                value = std::strtod(text, &end);
                endor::require(end != text, "Malformed trace row in " + path.string());
                text = *end == ',' ? end + 1 : end;
            }
            for (int column : wanted)
                values.push_back(row[column]);
            ++rows;
        }
        return values;
    }

    // Parse once, retaining only model inputs and the three interval columns.
    struct TrainingTrace
    {
        size_t rows;
        int columns;
        std::vector<double> matrix, intervals;
        std::vector<float> labels;
        TrainingTrace(const endor::fs::path &path, const std::vector<std::string> &features) : columns(features.size())
        {
            auto names = features;
            names.insert(names.end(), {"r", "qid", "dists"});
            auto values = read_columns(path, names, rows);
            endor::require(rows > 0, "Trace " + path.string() + " has no rows");
            matrix.resize(rows * columns);
            labels.resize(rows);
            intervals.resize(rows * 3);
            for (size_t row = 0; row < rows; ++row)
            {
                const auto *input = values.data() + row * names.size();
                std::copy_n(input, columns, matrix.data() + row * columns);
                labels[row] = input[columns];
                intervals[3 * row] = input[columns + 1];
                intervals[3 * row + 1] = input[columns + 2];
                intervals[3 * row + 2] = input[columns];
            }
        }
    };

    // Fit one LightGBM model on a learning trace, as DARTH+'s Python trainers did (LGBMRegressor
    // with its defaults, DARTH_ROUNDS rounds and DARTH_SEED) on the trace's features and recall labels.
    // `objective` is "objective=regression" or a quantile objective.
    inline void fit_model(const endor::ENDOROptions &options, const TrainingTrace &trace, const std::string &objective, const endor::fs::path &path)
    {
        const int threads = options.build_threads, rounds = options.setting_int("DARTH_ROUNDS");
        const auto &matrix = trace.matrix;
        const auto &labels = trace.labels;
        const auto rows = trace.rows;
        const int columns = trace.columns;
        std::string parameters = objective + " seed=" + options.setting("DARTH_SEED") + " verbosity=-1 num_threads=" + endor::to_text(threads);

        LGBM_SetMaxThreads(threads);
        DatasetHandle dataset;
        BoosterHandle booster;
        endor::require(LGBM_DatasetCreateFromMat(matrix.data(), C_API_DTYPE_FLOAT64, rows, columns, 1, parameters.c_str(), nullptr, &dataset) == 0 && LGBM_DatasetSetField(dataset, "label", labels.data(), rows, C_API_DTYPE_FLOAT32) == 0 && LGBM_BoosterCreate(dataset, parameters.c_str(), &booster) == 0, std::string("LightGBM setup failed: ") + LGBM_GetLastError());
        for (int round = 0; round < rounds; ++round)
        {
            int finished = 0;
            endor::require(LGBM_BoosterUpdateOneIter(booster, &finished) == 0, std::string("LightGBM training failed: ") + LGBM_GetLastError());
            if (finished)
                break;
        }
        endor::require(LGBM_BoosterSaveModel(booster, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, path.c_str()) == 0, std::string("LightGBM save failed: ") + LGBM_GetLastError());
        LGBM_BoosterFree(booster);
        LGBM_DatasetFree(dataset);
    }

    // DARTH+'s prediction intervals for one target, in distance computations: the
    // first prediction comes after half of the average distance count at which learning
    // queries first reach the target, and predictions are never closer than a tenth.
    struct Intervals
    {
        int initial, minimum; // ipi and mpi from the original paper
        int reaching;         // learning queries whose trace reaches the target
    };

    // Fit the intervals of every target on a learning trace, and write them in the order of
    // options.target_recalls.
    // Queries whose trace never reaches a target are left out of its average; if none
    // reaches it, the largest logged distance count stands in for the average.
    inline void fit_intervals(const endor::ENDOROptions &options, const TrainingTrace &trace, const endor::fs::path &path)
    {
        const auto rows = trace.rows;
        const auto &values = trace.intervals;
        std::ofstream out(path);
        out << "target,initial_prediction_interval,min_prediction_interval,reaching_queries\n";
        for (double target : options.target_recalls)
        {
            std::map<int, double> first; // qid -> first logged distance count with recall >= target
            double largest = 0;
            for (size_t row = 0; row < rows; ++row)
            {
                int qid = values[3 * row];
                double dists = values[3 * row + 1], recall = values[3 * row + 2];
                largest = std::max(largest, dists);
                if (recall + 1e-9 >= target && !first.count(qid))
                    first[qid] = dists;
            }
            double sum = 0;
            for (const auto &[qid, dists] : first)
                sum += dists;
            double average = first.empty() ? largest : sum / first.size();
            int initial = std::max(1, int(std::lround(average / 2))), minimum = std::max(1, int(std::lround(average / 10)));
            out << std::setprecision(17) << target << ',' << initial << ',' << minimum << ',' << first.size() << '\n';
        }
        endor::require(bool(out), "Cannot write " + path.string());
    }

    inline std::vector<Intervals> load_intervals(const endor::fs::path &path, size_t targets)
    {
        std::ifstream in(path);
        std::string line;
        std::getline(in, line);
        std::vector<Intervals> intervals;
        while (std::getline(in, line))
        {
            std::stringstream fields(line);
            std::string target;
            Intervals row;
            char comma;
            std::getline(fields, target, ',');
            fields >> row.initial >> comma >> row.minimum >> comma >> row.reaching;
            endor::require(bool(fields) && row.minimum >= 1 && row.initial >= row.minimum, "Invalid interval row in " + path.string());
            intervals.push_back(row);
        }
        endor::require(intervals.size() == targets, "Incomplete intervals in " + path.string());
        return intervals;
    }

    // Answers one query at a time with DARTH+'s search, for one k, target and model; each search thread needs its own.
    class Searcher
    {
    public:
        Searcher(Index &index, Variant variant, int k, int dimension, double target, const Intervals &intervals, const endor::fs::path &regression_model, const endor::fs::path &lower_quantile_model) : index(index), k(k), distances(k), labels(k), groundtruth(k, -1), regression_path(regression_model.string()), lower_path(lower_quantile_model.string()), manager(distances.data(), labels.data(), groundtruth.data(), 1, dimension, k, nullptr, nullptr)
        {
            char *lower = variant == Variant::plus_lower_bound ? lower_path.data() : nullptr;
            if (index.kind == IndexKind::hnsw)
                plus_hnsw = std::make_unique<faiss::DARTHPlusPredictorHNSW>(&manager, target, intervals.initial, intervals.minimum, false, regression_path.data(), lower);
            else
                plus_ivf = std::make_unique<faiss::DARTHPlusPredictorIVF>(&manager, target, intervals.initial, intervals.minimum, false, regression_path.data(), lower);
        }
        Searcher(const Searcher &) = delete;

        // The returned IDs and every distance computed, coarse centroids included.
        endor::ENDORResult operator()(const float *query)
        {
            manager.queries = query;
            manager.precompute_query_dimension_features();
            uint64_t count;
            if (index.kind == IndexKind::hnsw)
            {
                faiss::hnsw_stats.reset();
                index.hnsw->search_DARTH_plus(1, query, k, distances.data(), labels.data(), plus_hnsw.get());
                count = faiss::hnsw_stats.ndis;
            }
            else
            {
                faiss::indexIVF_stats.reset();
                index.ivf->search_DARTH_plus(1, query, k, distances.data(), labels.data(), plus_ivf.get());
                count = index.ivf->nlist + faiss::indexIVF_stats.ndis;
            }
            return endor::ENDORResult{{labels.begin(), labels.end()}, count, {}};
        }

    private:
        Index &index;
        int k;
        std::vector<float> distances;
        std::vector<faiss::idx_t> labels, groundtruth;
        std::string regression_path, lower_path;
        faiss::DeclarativeRecallDataManager manager;
        std::unique_ptr<faiss::DARTHPlusPredictorHNSW> plus_hnsw;
        std::unique_ptr<faiss::DARTHPlusPredictorIVF> plus_ivf;
    };

    // One variant's whole run, called by its runner's main().
    inline int run(int argc, char **argv, Variant variant, IndexKind kind)
    {
        endor::ENDOROptions options(argc, argv);
        ENDORDataLoader loader(options.data_dir, options.dataset, options.metric);
        auto base = loader.map_base_vectors();

        endor::ENDORScorer scorer(base, options.metric == "inner-product", options.build_threads);
        Index index = load_index(options, *base, kind);
        auto evaluation = endor::evaluation_queries(options, base->dimension);

        std::string method = method_name(variant, kind);
        const auto &features = model_features(kind);

        for (int k : options.k_values)
        {
            // 1. Fit on the learning queries
            endor::ENDORPreparation fitting(options, method, "k" + endor::to_text(k));
            fitting.steps = index.steps;
            int learning_count;
            endor::fs::path regression, lower, intervals_file;
            {
                // The learning queries and the parsed trace are needed for fitting only.
                endor::ENDORQueries learning(options, "learning", options.learning_queries, base->dimension);
                learning_count = learning.count;
                const std::string key = "DARTH/" + endor::to_text(int(kind)) + "/k" + endor::to_text(k) + "/" + index.identity + learning.identity;
                auto learning_trace = fitting.build_shared("learning_trace.csv", key, [&](const endor::fs::path &path) { record_learning_trace(options, index, learning, k, path); });
                // Load lazily: a variant that reuses all these artifacts need not parse the trace.
                std::unique_ptr<TrainingTrace> parsed;
                auto training = [&]() -> const TrainingTrace &
                {
                    if (!parsed)
                    {
                        parsed = std::make_unique<TrainingTrace>(learning_trace, features);
                    }
                    return *parsed;
                };
                // The regression model, and the lower-quantile model for lower bounds.
                regression = fitting.build_shared("regression_model.txt", key, [&](const endor::fs::path &path) { fit_model(options, training(), "objective=regression", path); });
                if (variant == Variant::plus_lower_bound)
                    lower = fitting.build("lower_quantile_model.txt", [&](const endor::fs::path &path) { fit_model(options, training(), "objective=quantile alpha=" + options.setting("DARTH_LOWER_QUANTILE"), path); });
                // Prediction intervals for every target, from the same training trace.
                intervals_file = fitting.build_shared("prediction_intervals.csv", key, [&](const endor::fs::path &path) { fit_intervals(options, training(), path); });
            }
            auto intervals = load_intervals(intervals_file, options.target_recalls.size());

            // 2. Evaluate each target, with its intervals, on the validation and testing queries.
            for (size_t t = 0; t < options.target_recalls.size(); ++t)
            {
                double target = options.target_recalls[t];
                const auto &chosen = intervals[t];
                // One searcher per search thread: each holds its own predictor and buffers.
                std::vector<std::unique_ptr<Searcher>> searchers;
                for (int thread = 0; thread < options.search_threads; ++thread)
                    searchers.push_back(std::make_unique<Searcher>(index, variant, k, base->dimension, target, chosen, regression, lower));
                endor::ENDORResultInfo info{method, k, target, index.identity, fitting.steps, {}, {{"initial_prediction_interval", chosen.initial}, {"min_prediction_interval", chosen.minimum}, {"learning_reaching_fraction", double(chosen.reaching) / learning_count}}};
                for (auto &queries : evaluation)
                    endor::evaluate(options, info, queries, scorer, [&](const float *query)
                    {
                        auto &searcher = *searchers[endor::search_thread()];
                        return endor::as_thread_zero([&] { return searcher(query); });
                    });
            }
        }
        return 0;
    }
} // namespace darth
