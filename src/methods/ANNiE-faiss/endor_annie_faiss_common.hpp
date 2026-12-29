#pragma once
// ANNiE-simple-faiss and ANNiE-quantile-faiss: ANNiE on the shared Faiss HNSW graph
// (endor_annie_faiss.hpp), for comparing ANNiE across the two HNSW backends. run() goes through the
// steps of ANNiE's runner (../ANNiE/endor_annie_common.hpp) on that graph, with identical inputs shared by
// the two variants within a fresh sweep:
//   coefficients.bin: the graph's clustering coefficients, once per graph;
//   1. fit, for each k and tuning target (options.tuning_target_recalls), on the learning queries:
//      labels.bin, turning_point.txt and features.bin, then the model, trained in this process as
//      for ANNiE (annie_endor::fit_model);
//   2. evaluate: native search of validation and testing queries, for the evaluated targets
//      (options.target_recalls). Each result also lists the tuning-only targets' preparation.
#include "endor_annie_faiss.hpp"

namespace annie_faiss
{
    using annie_endor::Loss;
    using annie_endor::TrainingRows;

    // Graph-only clustering coefficients, computed once for all k/targets in this invocation.
    inline std::vector<float> compute_clustering_coefficients(const endor::ENDOROptions &options, const Graph &graph, std::vector<endor::ENDORPreparationStep> &steps, const std::string &dependencies = "")
    {
        endor::ENDORPreparation shared(options, "ANNiE-faiss", "coefficients");
        shared.steps = steps;
        auto file = shared.build_shared("coefficients.bin", "ANNiE-faiss/coefficients/" + dependencies, [&](const endor::fs::path &path)
        {
            endor::ENDORPreparationThreads threads(options.build_threads);
            auto values = clustering_coefficients(graph);
            std::ofstream out(path, std::ios::binary);
            out.write((char *)values.data(), values.size() * sizeof(float));
            endor::require(bool(out), "Coefficient write failed");
        });
        const size_t count = size_t(graph.index.ntotal);
        endor::require(endor::fs::file_size(file) == count * sizeof(float), "Invalid coefficient output");
        std::vector<float> values(count);
        std::ifstream(file, std::ios::binary).read((char *)values.data(), values.size() * sizeof(float));
        steps = shared.steps;
        return values;
    }

    // annie_endor::prepare_training_rows on Faiss's graph: labels, turning point and features of one
    // (k, target).
    inline TrainingRows prepare_training_rows(const endor::ENDOROptions &options, const Graph &graph, const endor::ENDORQueries &learning, int k, double target, const std::vector<float> &coefficients, const std::vector<endor::ENDORPreparationStep> &steps, const std::string &dependencies = "")
    {
        endor::ENDORPreparation fitting(options, "ANNiE-faiss", "k" + endor::to_text(k) + "/target" + endor::to_text(target));
        fitting.steps = steps;
        const std::string key = "ANNiE-faiss/" + dependencies + learning.identity + "/k" + endor::to_text(k);
        const std::string target_key = key + "/target" + endor::to_text(target);
        // Labels: the distance work each learning query needs to reach the target.
        auto labels_file = fitting.build_shared("labels.bin", target_key, [&](const endor::fs::path &path)
        {
            std::vector<int> labels(learning.count);
            {
                endor::ENDORPreparationThreads threads(options.build_threads);
#pragma omp parallel for schedule(dynamic, 16)
                for (int i = 0; i < learning.count; ++i)
                    labels[i] = qe_label(graph, learning.query(i), learning.groundtruth_of(i), k, float(target));
            }
            std::ofstream out(path, std::ios::binary);
            out.write((char *)labels.data(), labels.size() * sizeof(int));
            endor::require(bool(out), "Label write failed");
        });
        std::vector<int> labels(learning.count);
        endor::require(endor::fs::file_size(labels_file) == labels.size() * sizeof(int), "Corrupt labels");
        std::ifstream(labels_file, std::ios::binary).read((char *)labels.data(), labels.size() * sizeof(int));

        // Where phase 1 ends (update_k, window_size).
        auto turning_point = fitting.build_shared("turning_point.txt", target_key, [&](const endor::fs::path &path)
        {
            endor::ENDORPreparationThreads threads(options.build_threads);
            auto [update_k, window_size] = tune_update_k_window(graph, learning.vectors.data(), learning.count, learning.dimension, labels, k);
            std::ofstream(path) << update_k << ' ' << window_size << '\n';
        });
        int update_k, window_size;
        std::ifstream in(turning_point);
        endor::require(bool(in >> update_k >> window_size) && update_k > 0 && window_size > 0, "Invalid turning point");

        // Features depend on k and the turning point, but not the target or model loss.
        endor::ENDORPreparation feature_stage(options, "ANNiE-faiss", "k" + endor::to_text(k) + "/features/" + endor::to_text(update_k) + "-" + endor::to_text(window_size));
        auto feature_file = feature_stage.build_shared("features.bin", key + "/" + endor::to_text(update_k) + "/" + endor::to_text(window_size), [&](const endor::fs::path &path)
        {
            std::vector<std::array<float, annie::kNumFeatures>> rows(learning.count);
            endor::for_each_query(learning.count, options.build_threads, [&](int i) { rows[i] = training_features(graph, learning.query(i), k, update_k, window_size, k, coefficients); });
            std::ofstream out(path, std::ios::binary);
            out.write(reinterpret_cast<const char *>(rows.data()), rows.size() * sizeof(rows[0]));
            endor::require(bool(out), "Feature write failed");
        });
        fitting.steps.insert(fitting.steps.end(), feature_stage.steps.begin(), feature_stage.steps.end());
        return TrainingRows{fitting, labels, update_k, window_size, feature_file};
    }

    // One variant's whole run, called by its runner's main().
    inline int run(int argc, char **argv, Loss loss)
    {
        endor::ENDOROptions options(argc, argv);
        for (int k : options.k_values)
            endor::require(k <= annie::kMaxNodeNum, "ANNiE k exceeds feature bitset capacity");
        const double quantile = options.setting_real("ANNIE_QUANTILE");
        endor::require(quantile == .9 || quantile == .95 || quantile == .99, "ANNiE supports quantiles 0.9, 0.95, 0.99");
        const std::string method = loss == Loss::quantile ? "ANNiE-quantile-faiss" : "ANNiE-simple-faiss";
        ENDORDataLoader loader(options.data_dir, options.dataset, options.metric);
        auto base = loader.map_base_vectors();
        endor::ENDORScorer scorer(base, options.metric == "inner-product", options.build_threads);
        auto faiss_graph = endor::load_faiss_hnsw_index(options, *base);
        const Graph graph{*faiss_graph.index, scorer.max_norm2};
        auto evaluation = endor::evaluation_queries(options, base->dimension);
        // The validated graph already identifies every base vector.
        const std::string dependencies = faiss_graph.identity;
        auto steps = faiss_graph.steps;
        auto graph_coefficients = compute_clustering_coefficients(options, graph, steps, dependencies);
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
                    trained.emplace(target, prepare_training_rows(options, graph, learning, k, target, graph_coefficients, steps, dependencies));
                    models[target] = annie_endor::fit_model(options, trained.at(target), learning, loss, quantile);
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
                endor::ENDORResultInfo info{method, k, target, faiss_graph.identity, endor::merge_steps(rows.fitting.steps, tuning_only), {"phase1_dists", "predicted_budget", "feature_us", "predict_us"}};
                for (auto &queries : evaluation)
                    endor::evaluate(options, info, queries, scorer, [&](const float *query)
                    {
                        // Feature extraction and model inference are part of the search.
                        annie::SearchStats stats;
                        const auto &predictor = *predictors[endor::search_thread()];
                        auto ids = search(graph, query, k, rows.update_k, rows.window_size, k, graph_coefficients, [&](const std::vector<double> &row)
                        {
                            // LightGBM indexes its prediction buffer by OpenMP thread number.
                            return annie::budget_from_log_ndc(endor::as_thread_zero([&] { return predictor.log_ndc(row); }));
                        }, &stats);
                        return endor::ENDORResult{{ids.begin(), ids.end()}, uint64_t(stats.ndc), {double(stats.phase1_ndc), double(stats.budget), stats.feature_us, stats.predict_us}};
                    });
            }
        }
        return 0;
    }
} // namespace annie_faiss
