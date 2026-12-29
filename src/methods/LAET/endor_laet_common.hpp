#pragma once
// Endor adaptation of LAET's learned termination in faiss-learned-termination's
// IndexIVF.cpp and HNSW.cpp (Facebook/Faiss, MIT license; see docs/method_repo_changes/LAET.upstream.json).
// Keep its query/intermediate-distance features and nearest-neighbor work label,
// while supporting raw IP (as well as L2), arbitrary k and bounded preparation on shared indexes.
//
// How LAET stops: part-way through a search it captures features of the query and of the
// results so far, and a LightGBM model predicts the work the query needs. That prediction,
// times a tuned multiplier, is the search's budget.
//
// The point at which it predicts (the effort after which features are captured) is swept too:
// every value of LAET_IVF_PREDICT_AFTER (lists) or LAET_HNSW_PREDICT_AFTER (layer-zero distances),
// each with its own model, since the features depend on it.
//
// run() goes through these steps, rebuilt in a fresh work directory except the search:
//   1. fit: for every k and prediction point, features.bin, the features and label of each
//      learning query; then model.txt, the model, trained in this process (train_model,
//      endor_laet_train.hpp);
//   2. tune: tuning.csv, a sweep of the prediction point and multiplier on tuning queries, which
//      picks one setting per tuning target (tuned_targets.csv);
//   3. evaluate: search of validation and testing queries with the setting of each evaluated target.
#include "../../endor/endor_adaptive_ivf.hpp"
#include "../../endor/endor_regression.hpp"
#include "../../endor/endor_tuning.hpp"
#include "../../endor/endor_faiss_hnsw.hpp"
#include "endor_laet_train.hpp"
#include <optional>
#include <queue>

namespace laet
{
    // What one search produced: its answer, the features it captured, its training label
    // (without a model), and its effort: lists scanned (IVF) or layer-zero distances (HNSW).
    // `limited`: its learned budget, below the cap, stopped it; otherwise every larger budget
    // gives the same search.
    struct Observation
    {
        endor::ENDORResult result;
        std::vector<double> features;
        double label = 1;
        int effort = 0;
        bool limited = false;
    };

    // The index LAET searches: Engine<hnsw> walks the shared Faiss HNSW graph,
    // Engine<ivf> scans the shared IVF lists.
    constexpr bool hnsw = true, ivf = false;

    // LAET's search on one index. With a model, it predicts a budget and stops there. Without
    // one, it stops once it has what a learning query's training row needs.
    template <bool Graph>
    class Engine
    {
        const endor::ENDOROptions &o;
        const ENDORDataLoader::MappedBase &base;
        double max_norm2;
        std::unique_ptr<faiss::IndexIVFFlat> ivf;
        // IVF: the list holding each base row, for the training label.
        std::vector<int> row_list;
        // HNSW: visited[id] == visit marks a node seen by this search, with no clearing between
        // searches. Each search thread (SEARCH_THREADS) has its own pair, so queries can run in
        // parallel.
        std::vector<std::vector<uint32_t>> visited_by_thread;
        std::vector<uint32_t> visit_by_thread;

    public:
        std::unique_ptr<faiss::IndexHNSWFlat> graph;
        // cap: the most effort a search may spend. thresholds: the efforts at which features may be
        // captured (the prediction points swept), increasing, each at most the cap (HNSW: a quarter).
        int cap;
        std::vector<int> thresholds;
        endor::fs::path path;
        std::string identity;
        std::vector<endor::ENDORPreparationStep> preparation;
        Engine(const endor::ENDOROptions &o, const ENDORDataLoader::MappedBase &base, double max_norm2) : o(o), base(base), max_norm2(max_norm2)
        {
            if constexpr (Graph)
            {
                auto loaded = endor::load_faiss_hnsw_index(o, base);
                graph = std::move(loaded.index);
                path = loaded.path;
                identity = loaded.identity;
                preparation = loaded.steps;
                visited_by_thread.assign(std::max(o.build_threads, o.search_threads), std::vector<uint32_t>(base.count));
                visit_by_thread.assign(visited_by_thread.size(), 0);
                // Effort counts layer-zero distances. efSearch bounds the search; the cap is a guard
                // above a full efSearch search (LAET_MAX_DISTS).
                cap = std::min(o.setting_int("LAET_MAX_DISTS"), std::max(1, base.count - 1));
                thresholds = clamped(o.setting_list<int>("LAET_HNSW_PREDICT_AFTER"), std::max(1, cap / 4));
            }
            else
            {
                auto loaded = endor::load_ivf_index(o, base);
                ivf = std::move(loaded.index);
                path = loaded.path;
                identity = loaded.identity;
                preparation = loaded.steps;
                // Effort counts lists.
                cap = o.nprobe;
                thresholds = clamped(o.setting_list<int>("LAET_IVF_PREDICT_AFTER"), cap);
                row_list = endor::ivf_row_lists(*ivf);
                // Include centroids in the feature lift's norm bound (inner product).
                this->max_norm2 = endor::ivf_lift_norm2(*ivf, this->max_norm2);
            }
        }

        // One search, capturing features (and predicting, with a model) after `threshold` effort, one
        // of `thresholds`. For a training row, pass no model and the query's nearest true row, `nearest`.
        Observation search(const float *query, int k, const endor::ENDORRegressionModel *model, double multiplier, int threshold, int nearest = -1)
        {
            if constexpr (Graph)
                return search_graph(query, k, model, multiplier, threshold, nearest);
            else
                return search_ivf(query, k, model, multiplier, threshold, nearest);
        }

    private:
        // The prediction points of a setting list: each at most `most` and positive, without repeats, increasing.
        static std::vector<int> clamped(const std::vector<int> &values, int most)
        {
            std::set<int> kept;
            for (int value : values)
            {
                endor::require(value > 0, "LAET prediction points must be positive");
                kept.insert(std::min(value, most));
            }
            endor::require(!kept.empty(), "No LAET prediction points");
            return {kept.begin(), kept.end()};
        }

        Observation search_ivf(const float *query, int k, const endor::ENDORRegressionModel *model, double multiplier, int threshold, int nearest)
        {
            Observation out;
            endor::ENDORIVFSearch scan(*ivf, query, k);
            endor::ENDORFeatureDistances lift(query, base.dimension, max_norm2, scan.inner_product);
            // Features known before any list is scanned: the query, and how far its 10th, 20th
            // ... 100th nearest centroids are relative to its nearest.
            out.features.assign(query, query + base.dimension);
            double first = lift.distance(scan.coarse[0]);
            for (int rank = 10; rank <= 100; rank += 10)
                out.features.push_back(lift.distance(scan.coarse[std::min(rank, o.nlist) - 1]) / (first + 1e-10));
            // Original IVF labels are the rank of the list containing the nearest
            // ground-truth row, independent of the recall target and query k.
            if (!model)
            {
                auto found = std::find(scan.lists.begin(), scan.lists.end(), row_list.at(nearest));
                out.label = 1 + (found - scan.lists.begin());
            }
            // A training row needs only the features, so it stops at the threshold.
            int budget = model ? cap : threshold;
            while (scan.scanned < budget)
            {
                scan.scan();
                // Add features of the results so far, and let the model set the budget.
                if (scan.scanned == threshold)
                {
                    auto best = scan.ordered();
                    double d1 = lift.distance(best[0].first), d10 = lift.distance(best[std::min(k, 10) - 1].first);
                    out.features.insert(out.features.end(), {d1, d10, d1 / (d10 + 1e-10), d1 / (first + 1e-10)});
                    if (model)
                    {
                        double prediction = std::max(1.0, model->predict(out.features.data(), out.features.size()));
                        budget = int(std::min(double(cap), std::ceil(prediction * multiplier)));
                    }
                }
            }
            out.effort = scan.scanned;
            out.limited = model && budget < cap;
            out.result = scan.result();
            return out;
        }

        Observation search_graph(const float *query, int k, const endor::ENDORRegressionModel *model, double multiplier, int threshold, int groundtruth)
        {
            Observation out;
            const auto &h = graph->hnsw;
            std::unique_ptr<faiss::DistanceComputer> computer(graph->storage->get_distance_computer());
            computer->set_query(query);
            // The search orders nodes by a distance, smaller is better: the negated inner product,
            // or the squared L2 distance. `raw` turns it back into the index's own value.
            const bool inner_product = graph->metric_type == faiss::METRIC_INNER_PRODUCT;
            auto distance = [&](int id)
            {
                ++out.result.distance_count;
                float value = (*computer)(id);
                return inner_product ? -value : value;
            };
            auto raw = [&](float d) { return inner_product ? -d : d; };
            int nearest = h.entry_point;
            endor::require(nearest >= 0, "Empty LAET graph");
            float distance_nearest = distance(nearest);
            // LAET uses ordinary greedy descent above layer zero. Every distance,
            // including repeated upper-layer evaluations, is included in reporting.
            for (int level = h.max_level; level >= 1; --level)
            {
                bool changed;
                do
                {
                    changed = false;
                    size_t begin, end;
                    h.neighbor_range(nearest, level, &begin, &end);
                    for (size_t j = begin; j < end && h.neighbors[j] >= 0; ++j)
                    {
                        int id = h.neighbors[j];
                        float d = distance(id);
                        if (d < distance_nearest)
                        {
                            nearest = id;
                            distance_nearest = d;
                            changed = true;
                        }
                    }
                } while (changed);
            }
            // This search thread's visited array and mark.
            auto &visited = visited_by_thread[endor::search_thread()];
            uint32_t &visit = visit_by_thread[endor::search_thread()];
            if (++visit == 0)
            {
                std::fill(visited.begin(), visited.end(), 0);
                ++visit;
            }
            using Node = std::pair<float, int64_t>;
            std::priority_queue<Node, std::vector<Node>, std::greater<Node>> candidates;
            std::priority_queue<Node> best;
            candidates.emplace(distance_nearest, nearest);
            best.emplace(distance_nearest, nearest);
            visited[nearest] = visit;
            endor::ENDORFeatureDistances lift(query, base.dimension, max_norm2, inner_product);
            double first = lift.distance(raw(distance_nearest));
            bool captured = false;
            int label = nearest == groundtruth ? 1 : -1, budget = cap;
            // Capture the features from the results so far, and let the model set the budget.
            auto capture = [&]
            {
                auto copy = best;
                std::vector<Node> ordered;
                while (!copy.empty())
                {
                    ordered.push_back(copy.top());
                    copy.pop();
                }
                std::reverse(ordered.begin(), ordered.end());
                double d1 = lift.distance(raw(ordered[0].first));
                int rank = std::min(k, 10) - 1;
                double d10 = rank < int(ordered.size()) ? lift.distance(raw(ordered[rank].first)) : lift.upper;
                out.features.assign(query, query + base.dimension);
                out.features.insert(out.features.end(), {first, d1, d10, d1 / (first + 1e-10), d10 / (first + 1e-10)});
                captured = true;
                if (model)
                {
                    // LAET-HNSW predicts log2 of layer-zero distance work.
                    double prediction = std::clamp(model->predict(out.features.data(), out.features.size()), 0.0, std::log2(double(cap)));
                    budget = int(std::min(double(cap), std::ceil(std::exp2(prediction) * multiplier)));
                }
            };
            // Best-first search of layer zero, bounded as HNSW's at efSearch (HNSW_EF_SEARCH, the
            // ceiling of every HNSW method): `best` keeps the ef nearest nodes found, a node becomes a
            // candidate only if it enters `best`, and the search ends once the nearest candidate is
            // farther than all of them. (Upstream LAET kept every node as a candidate, without that
            // end.) Budgets are checked after every distance, so no search exceeds its budget.
            const size_t ef = size_t(std::max(o.ef_search, k));
            bool done = false;
            while (!candidates.empty() && !done)
            {
                auto [candidate_distance, node] = candidates.top();
                if (best.size() == ef && candidate_distance > best.top().first)
                    break;
                candidates.pop();
                size_t begin, end;
                h.neighbor_range(node, 0, &begin, &end);
                for (size_t j = begin; j < end && h.neighbors[j] >= 0 && !done; ++j)
                {
                    int id = h.neighbors[j];
                    if (visited[id] == visit)
                        continue;
                    visited[id] = visit;
                    float d = distance(id);
                    ++out.effort;
                    if (best.size() < ef || Node(d, id) < best.top())
                    {
                        if (best.size() == ef)
                            best.pop();
                        best.emplace(d, id);
                        candidates.emplace(d, id);
                    }
                    if (label < 0 && id == groundtruth)
                        label = out.effort;
                    if (!captured && out.effort >= threshold)
                        capture();
                    done = (model && out.effort >= budget) || (!model && captured && label >= 0) || out.effort >= cap;
                }
            }
            out.limited = model && budget < cap && out.effort >= budget;
            if (!captured)
                capture();
            // A nearest neighbor the whole search (to its efSearch end, or the cap) does not reach is
            // censored at the work it spent; tuning still measures the resulting actual ID recall.
            out.label = std::log2(double(label >= 0 ? label : std::max(1, out.effort)));
            while (best.size() > size_t(k))
                best.pop();
            while (!best.empty())
            {
                out.result.ids.push_back(best.top().second);
                best.pop();
            }
            std::reverse(out.result.ids.begin(), out.result.ids.end());
            return out;
        }
    };

    // The learned predictor for one k and prediction point: learning-query features and labels,
    // then LAET's LightGBM regressor, trained in this process.
    struct Fitted
    {
        endor::fs::path model;
        std::vector<endor::ENDORPreparationStep> steps;
    };
    template <bool Graph>
    Fitted fit_model(const endor::ENDOROptions &options, Engine<Graph> &engine, const std::string &method, const endor::ENDORQueries &learning, int k, int threshold)
    {
        // One training row per learning query: the rows' features (row-major doubles), then their labels.
        endor::ENDORPreparation fitting(options, method, "k" + endor::to_text(k) + "/training/after" + endor::to_text(threshold));
        fitting.steps = engine.preparation;
        auto features = fitting.build("features.bin", [&](const endor::fs::path &path)
        {
            std::ofstream out(path, std::ios::binary);
            std::vector<double> labels;
            size_t columns = 0;
            for (int begin = 0; begin < learning.count; begin += options.build_threads)
            {
                int count = std::min(options.build_threads, learning.count - begin);
                std::vector<Observation> batch(count);
                endor::for_each_query(count, options.build_threads, [&](int offset)
                {
                    int i = begin + offset;
                    batch[offset] = engine.search(learning.query(i), k, nullptr, 1, threshold, learning.groundtruth_of(i)[0]);
                });
                for (const auto &observation : batch)
                {
                    if (labels.empty())
                        columns = observation.features.size();
                    endor::require(observation.features.size() == columns, "LAET feature count changed");
                    for (double value : observation.features)
                        endor::require(std::isfinite(value), "Nonfinite LAET feature");
                    out.write(reinterpret_cast<const char *>(observation.features.data()), columns * sizeof(double));
                    labels.push_back(observation.label);
                }
            }
            out.write(reinterpret_cast<const char *>(labels.data()), labels.size() * sizeof(double));
            endor::require(bool(out), "Cannot write LAET features");
        });
        auto model = fitting.build("model.txt", [&](const endor::fs::path &path) { train_model(features, learning.count, options.build_threads, options.setting_int("LAET_ROUNDS"), options.setting_int("LAET_LEAVES"), options.setting("LAET_LEARNING_RATE"), options.setting_int("LAET_MIN_DATA_IN_LEAF"), options.setting("LAET_SEED"), path); });
        return Fitted{model, fitting.steps};
    }

    // One variant's whole run, called by its runner's main().
    template <bool Graph>
    int run(int argc, char **argv)
    {
        endor::ENDOROptions options(argc, argv);
        const std::string method = Graph ? "LAET-HNSW" : "LAET-IVF";
        ENDORDataLoader loader(options.data_dir, options.dataset, options.metric);
        auto base = loader.map_base_vectors();
        endor::ENDORScorer scorer(base, options.metric == "inner-product", options.build_threads);
        Engine<Graph> engine(options, *base, scorer.max_norm2);
        endor::ENDORQueries tuning(options, "tuning", options.tuning_queries, base->dimension);
        auto evaluation = endor::evaluation_queries(options, base->dimension);
        for (int k : options.k_values)
        {
            // 1. Fit one model per prediction point on the learning queries, loaded for this step only.
            std::vector<Fitted> fitted;
            {
                endor::ENDORQueries learning(options, "learning", options.learning_queries, base->dimension);
                for (int threshold : engine.thresholds)
                    fitted.push_back(fit_model(options, engine, method, learning, k, threshold));
            }
            std::vector<std::unique_ptr<endor::ENDORRegressionModel>> models;
            for (const auto &model : fitted)
                models.push_back(std::make_unique<endor::ENDORRegressionModel>(model.model.string()));

            // 2. Tune: measure every prediction point with every multiplier of the grid
            // (LAET_MULTIPLIERS in experiments/endor.conf, with the effort cap) on the tuning queries.
            auto multiplier_list = options.setting_list<double>("LAET_MULTIPLIERS");
            std::set<double> multiplier_values(multiplier_list.begin(), multiplier_list.end());
            multiplier_values.insert(double(engine.cap));
            std::vector<double> multipliers(multiplier_values.begin(), multiplier_values.end());
            struct Setting
            {
                size_t point; // index into engine.thresholds and models
                double multiplier;
            };
            std::vector<Setting> settings;
            std::vector<std::string> labels;
            for (size_t point = 0; point < engine.thresholds.size(); ++point)
                for (double multiplier : multipliers)
                {
                    settings.push_back({point, multiplier});
                    labels.push_back("predict_after=" + endor::to_text(engine.thresholds[point]) + ";multiplier=" + endor::to_text(multiplier));
                }
            // One LAET query; its per-query value is the effort it spent.
            auto search = [&](const float *query, const Setting &setting)
            {
                auto observation = engine.search(query, k, models[setting.point].get(), setting.multiplier, engine.thresholds[setting.point]);
                observation.result.per_query_values = {double(observation.effort)};
                return observation;
            };
            // The tuning sweep measures the current effort cap.
            endor::ENDORPreparation tuning_stage(options, method, "k" + endor::to_text(k) + "/tuning");
            for (const auto &model : fitted)
                tuning_stage.steps = endor::merge_steps(tuning_stage.steps, {model.steps});
            std::map<double, endor::ENDORTuningTrial> chosen;
            {
                // Multipliers increase within a prediction point. Once a tuning query's budget no
                // longer stops it, every larger multiplier at that point follows exactly the same
                // search path, so reuse its result (released before evaluating).
                std::vector<std::vector<std::optional<endor::ENDORResult>>> unlimited(engine.thresholds.size(), std::vector<std::optional<endor::ENDORResult>>(tuning.count));
                auto trials = endor::tune_grid(tuning_stage, tuning, k, labels, [&](int i, size_t candidate) -> endor::ENDORResult
                {
                    const auto &setting = settings[candidate];
                    auto &reused = unlimited[setting.point][i];
                    if (reused)
                        return *reused;
                    auto observation = search(tuning.query(i), setting);
                    if (!observation.limited)
                        reused = observation.result;
                    return observation.result;
                }, options.search_threads);
                chosen = endor::select_targets(tuning_stage, trials, labels, options.tuning_target_recalls);
            }

            for (double target : options.target_recalls)
            {
                const auto &setting = settings[chosen.at(target).candidate];

                // 3. Evaluate it on the validation and testing queries.
                endor::ENDORResultInfo info{method, k, target, engine.identity, tuning_stage.steps, {"effort"}, endor::tuned_setting({{"predict_after", engine.thresholds[setting.point]}, {"multiplier", setting.multiplier}}, chosen.at(target), target)};
                for (auto &queries : evaluation)
                    endor::evaluate(options, info, queries, scorer, [&](const float *query) { return search(query, setting).result; });
            }
        }
        return 0;
    }
} // namespace laet
