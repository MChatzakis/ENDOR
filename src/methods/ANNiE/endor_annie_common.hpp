#pragma once
// ANNiE on the shared hnswlib graph. ANNiE searches in two phases: the first collects
// features of the query's search, a LightGBM model turns them into a distance budget, and
// the second spends that budget. The two runners differ only in the loss of that model.
//
// run() goes through these steps, with identical inputs shared within a fresh sweep:
//   coefficients.bin: the graph's clustering coefficients, once per graph
//     (compute_clustering_coefficients);
//   1. fit, for each k and tuning target (options.tuning_target_recalls), on the learning queries:
//      labels.bin, the distance work each learning query needs (prepare_training_rows),
//      turning_point.txt, where the first phase ends (update_k, window_size),
//      features.bin, each learning query's features at the turning point,
//      then the model, trained in this process (fit_model, with endor_annie_train.hpp);
//   2. evaluate: native search of validation and testing queries, for the evaluated targets
//      (options.target_recalls). Each result also lists the tuning-only targets' preparation.
// ANNiE has a model per target, so, as every method with a per-target setting, it prepares every
// tuning target, which a deployment may be asked for (docs/DESIGN.md "Tuning targets").
// ANNiE has no tuning step.

#define USE_SIMD
#include "src/annie_e2e.h"

// The vendored hnswlib expects Metric and FeatureCollector from annie_e2e.h.
#include "../../endor/endor_hnsw.hpp"
#include "../../endor/endor_tuning.hpp"
#include "endor_annie_train.hpp"
#include <map>
namespace annie_endor
{
    using Graph = hnswlib::HierarchicalNSW<float>;

    enum class Loss
    {
        simple,
        quantile
    };

    // Graph-only clustering coefficients, computed once for all k/targets in this invocation.
    inline std::vector<float> compute_clustering_coefficients(const endor::ENDOROptions &options, Graph &graph, int base_count, std::vector<endor::ENDORPreparationStep> &steps, const std::string &dependencies = "")
    {
        endor::ENDORPreparation shared(options, "ANNiE", "coefficients");
        shared.steps = steps;
        auto file = shared.build_shared("coefficients.bin", "ANNiE/coefficients/" + dependencies, [&](const endor::fs::path &path)
        {
            endor::ENDORPreparationThreads threads(options.build_threads);
            auto values = annie::clustering_coefficients(graph);
            std::ofstream out(path, std::ios::binary);
            out.write((char *)values.data(), values.size() * sizeof(float));
            endor::require(bool(out), "Coefficient write failed");
        });
        endor::require(endor::fs::file_size(file) == size_t(base_count) * sizeof(float), "Invalid coefficient output");
        std::vector<float> values(base_count);
        std::ifstream(file, std::ios::binary).read((char *)values.data(), values.size() * sizeof(float));
        steps = shared.steps;
        return values;
    }

    struct TrainingRows
    {
        endor::ENDORPreparation fitting; // this (k, target)'s stage, which fit_model() adds the model to
        std::vector<int> labels;
        int update_k, window_size; // the turning point of the phase-1 search
        endor::fs::path features;  // features.bin: each learning query's features at the turning point
    };

    inline TrainingRows prepare_training_rows(const endor::ENDOROptions &options, Graph &graph, const endor::ENDORQueries &learning, int k, double target, const std::vector<float> &coefficients, const std::vector<endor::ENDORPreparationStep> &steps, const std::string &dependencies = "")
    {
        endor::ENDORPreparation fitting(options, "ANNiE", "k" + endor::to_text(k) + "/target" + endor::to_text(target));
        fitting.steps = steps;
        const std::string key = "ANNiE/" + dependencies + learning.identity + "/k" + endor::to_text(k);
        const std::string target_key = key + "/target" + endor::to_text(target);
        // Labels measure distance work needed to reach the target on learning
        // queries. Capped labels are not a guarantee of success.
        auto labels_file = fitting.build_shared("labels.bin", target_key, [&](const endor::fs::path &path)
        {
            std::vector<int> labels(learning.count);
            {
                endor::ENDORPreparationThreads threads(options.build_threads);
#pragma omp parallel for schedule(dynamic, 16)
                for (int i = 0; i < learning.count; ++i)
                    labels[i] = annie::qe_label(graph, learning.query(i), learning.groundtruth_of(i), k, target);
            }
            std::ofstream out(path, std::ios::binary);
            out.write((char *)labels.data(), labels.size() * sizeof(int));
            endor::require(bool(out), "Label write failed");
        });
        std::vector<int> labels(learning.count);
        endor::require(endor::fs::file_size(labels_file) == labels.size() * sizeof(int), "Corrupt labels");
        std::ifstream(labels_file, std::ios::binary).read((char *)labels.data(), labels.size() * sizeof(int));

        // Choose where to collect features and switch to model-guided search.
        // Both losses use the same turning-point selection procedure.
        auto turning_point = fitting.build_shared("turning_point.txt", target_key, [&](const endor::fs::path &path)
        {
            endor::ENDORPreparationThreads threads(options.build_threads);
            auto [update_k, window_size] = annie::tune_update_k_window(graph, learning.vectors.data(), learning.count, learning.dimension, labels, k);
            std::ofstream(path) << update_k << ' ' << window_size << '\n';
        });
        int update_k, window_size;
        std::ifstream in(turning_point);
        endor::require(bool(in >> update_k >> window_size) && update_k > 0 && window_size > 0, "Invalid turning point");

        // Features depend on k and the turning point, but not the target or model loss.
        endor::ENDORPreparation feature_stage(options, "ANNiE", "k" + endor::to_text(k) + "/features/" + endor::to_text(update_k) + "-" + endor::to_text(window_size));
        auto feature_file = feature_stage.build_shared("features.bin", key + "/" + endor::to_text(update_k) + "/" + endor::to_text(window_size), [&](const endor::fs::path &path)
        {
            std::vector<std::array<float, annie::kNumFeatures>> rows(learning.count);
            endor::for_each_query(learning.count, options.build_threads, [&](int i) { rows[i] = annie::training_features(graph, learning.query(i), k, update_k, window_size, k, coefficients); });
            std::ofstream out(path, std::ios::binary);
            out.write(reinterpret_cast<const char *>(rows.data()), rows.size() * sizeof(rows[0]));
            endor::require(bool(out), "Feature write failed");
        });
        fitting.steps.insert(fitting.steps.end(), feature_stage.steps.begin(), feature_stage.steps.end());
        return TrainingRows{fitting, labels, update_k, window_size, feature_file};
    }

    // The budget model of one (k, target), trained in this process on its rows (endor_annie_train.hpp)
    // with the variant's loss, and added to the rows' stage. Only the loss and model file differ
    // between the two variants. Each training row is a learning query's features, then its vector.
    inline endor::fs::path fit_model(const endor::ENDOROptions &options, TrainingRows &rows, const endor::ENDORQueries &learning, Loss loss, double quantile)
    {
        std::string model_name = loss == Loss::quantile ? "quantile" + endor::to_text(quantile) + ".txt" : "simple.txt";
        std::string loss_name = loss == Loss::quantile ? "quant" + endor::to_text(quantile) : "l1";
        return rows.fitting.build(model_name, [&](const endor::fs::path &path)
        {
            std::vector<std::array<float, annie::kNumFeatures>> features(learning.count);
            endor::require(endor::fs::file_size(rows.features) == features.size() * sizeof(features[0]), "Invalid ANNiE feature file");
            std::ifstream in(rows.features, std::ios::binary);
            endor::require(bool(in.read(reinterpret_cast<char *>(features.data()), features.size() * sizeof(features[0]))), "Cannot read ANNiE features");
            const int columns = annie::kNumFeatures + learning.dimension;
            std::vector<float> matrix;
            matrix.reserve(size_t(learning.count) * columns);
            for (int i = 0; i < learning.count; ++i)
            {
                for (float value : features[i])
                {
                    endor::require(std::isfinite(value), "Nonfinite ANNiE feature");
                    matrix.push_back(value);
                }
                matrix.insert(matrix.end(), learning.query(i), learning.query(i) + learning.dimension);
            }
            std::vector<std::string> names(annie::feature_names().begin(), annie::feature_names().end());
            for (int j = 0; j < learning.dimension; ++j)
                names.push_back("q" + std::to_string(j));
            train_budget_model(matrix, columns, rows.labels, annie::kLabelCap, names, loss_name, options.build_threads, path);
        });
    }

    // One variant's whole run, called by its runner's main().
    inline int run(int argc, char **argv, Loss loss)
    {
        endor::ENDOROptions options(argc, argv);
        for (int k : options.k_values)
            endor::require(k <= annie::kMaxNodeNum, "ANNiE k exceeds feature bitset capacity");

        const double quantile = options.setting_real("ANNIE_QUANTILE");
        endor::require(quantile == .9 || quantile == .95 || quantile == .99, "ANNiE supports quantiles 0.9, 0.95, 0.99");
        const std::string method = loss == Loss::quantile ? "ANNiE-quantile" : "ANNiE-simple";
        ENDORDataLoader loader(options.data_dir, options.dataset, options.metric);
        auto base = loader.map_base_vectors();
        endor::ENDORScorer scorer(base, options.metric == "inner-product", options.build_threads);
        // Lift raw-IP distances for nonnegative feature ratios (squared L2 needs none), and use full
        // HNSW upper-layer descent consistently during labeling, training and search.
        endor::ENDORCountingSpace space(base->dimension, options.metric, scorer.max_norm2, true);
        auto graph = endor::load_hnswlib_index(options, *base, space);
        graph.index->endor_hierarchy = true;
        auto evaluation = endor::evaluation_queries(options, base->dimension);
        // The validated graph already identifies every base vector; avoid another full-base hash.
        const std::string dependencies = graph.identity;
        auto steps = graph.steps;
        auto graph_coefficients = compute_clustering_coefficients(options, *graph.index, base->count, steps, dependencies);
        for (int k : options.k_values)
        {
            // 1. Fit every tuning target on the learning queries, loaded for this k only: its training
            // rows, then its budget model.
            std::map<double, TrainingRows> trained;
            std::map<double, endor::fs::path> models;
            {
                endor::ENDORQueries learning(options, "learning", options.learning_queries, base->dimension);
                for (double target : options.tuning_target_recalls)
                {
                    trained.emplace(target, prepare_training_rows(options, *graph.index, learning, k, target, graph_coefficients, steps, dependencies));
                    models[target] = fit_model(options, trained.at(target), learning, loss, quantile);
                    trained.at(target).labels = {}; // only the training needed them
                }
            }
            // Every evaluated result lists the tuning-only targets' preparation too, so that its
            // _preparation.csv holds the whole setup (as QBAT-IVF's, Auncel's and ConANN's).
            std::vector<std::vector<endor::ENDORPreparationStep>> tuning_only;
            for (double target : options.tuning_only_targets())
                tuning_only.push_back(trained.at(target).fitting.steps);
            for (double target : options.target_recalls)
            {
                const auto &rows = trained.at(target);
                // One predictor per search thread: LightGBM's fast single-row path is not thread-safe.
                std::vector<std::unique_ptr<annie::Predictor>> predictors;
                for (int thread = 0; thread < options.search_threads; ++thread)
                    predictors.push_back(std::make_unique<annie::Predictor>(models.at(target).string(), annie::kNumFeatures + base->dimension));

                // 2. Evaluate on the validation and testing queries (ANNiE has no tuning step).
                endor::ENDORResultInfo info{method, k, target, graph.identity, endor::merge_steps(rows.fitting.steps, tuning_only), {"phase1_dists", "predicted_budget", "feature_us", "predict_us"}};
                for (auto &queries : evaluation)
                    endor::evaluate(options, info, queries, scorer, [&](const float *query)
                    {
                        // Feature extraction and model inference are part of the search.
                        // The predictor outputs log work; search consumes a work budget.
                        annie::SearchStats stats;
                        endor::ENDORCountingSpace::reset();
                        const auto &predictor = *predictors[endor::search_thread()];
                        auto ids = annie::search(*graph.index, query, base->dimension, k, rows.update_k, rows.window_size, k, graph_coefficients, [&](const std::vector<double> &row)
                        {
                            // LightGBM indexes its prediction buffer by OpenMP thread number.
                            return annie::budget_from_log_ndc(endor::as_thread_zero([&] { return predictor.log_ndc(row); }));
                        }, &stats);
                        return endor::ENDORResult{{ids.begin(), ids.end()}, endor::ENDORCountingSpace::count, {double(stats.phase1_ndc), double(stats.budget), stats.feature_us, stats.predict_us}};
                    });
            }
        }
        return 0;
    }
} // namespace annie_endor
