#pragma once
// QBAT (Bae et al., "QBAT: Model-based Query Budget Autotuner for Clustering-based Approximate
// Nearest Neighbor Search", PVLDB 19(11), 2026; https://research.google/pubs/qbat-model-based-query-budget-autotuner-for-clustering-based-approximate-nearest-neighbor-search/) on the shared IVF
// index. The authors' code is not public:
// this is QBAT (ML) in consistency mode, from the paper's Sections 4.1 to 4.3.
//
// How QBAT stops: before scanning anything, a LightGBM model predicts the query's budget, the
// number of nearest lists it scans, from two features of its distances to the centroids
// (Section 4.2), both over the centroids ranked nearest first:
//   - the nearest centroid's distance over the mean distance to the N nearest;
//   - the standard deviation of the distances to the centroids ranked p20 to p80.
// N, p20 and p80 come from the training budgets: N covers 99% of them, p20 and p80 are their 20th
// and 80th percentiles. The search scans the predicted budget times a factor, tuned per target as
// PCE-IVFPQ's scaling factor is: the factor 1 is QBAT as published, and the tuning picks the
// cheapest factor whose mean recall on the tuning queries reaches the target.
//
// A learning query's training budget (consistency mode, Section 4.1) is the fewest nearest lists
// whose scan finds ceil(target x k) of its k nearest neighbours, which its ground truth gives. The
// model is LightGBM's quantile regression at alpha 0.5, the median (Section 4.3), with LightGBM's
// other settings at their defaults, since the paper gives none; one per k and target.
//
// fit_model() goes through these steps on the learning queries, in this run's work directory:
//   1. training_rows: rows.csv, each learning query's features and budget, and ranks.txt, N,
//      p20 and p80;
//   2. model.txt: the LightGBM model.
#include "../../endor/endor_adaptive_ivf.hpp"
#include "../../endor/endor_regression.hpp"
#include "../../endor/endor_tuning.hpp"
#include <array>

namespace qbat
{
    // The centroid ranks the features read, from the training budgets.
    struct Ranks
    {
        int candidates = 0;    // N: the distances whose mean normalizes the nearest one
        int low = 0, high = 0; // p20 and p80: the ranks whose distances give the deviation
    };

    // A query's two features, from its ranked centroids (rank 1 is the nearest). The distances
    // are Euclidean on L2. On inner product, the shared IVF ranks centroids by inner product, so a
    // distance is the lifted one, sqrt(|q|^2 + M^2 - 2 q.c), which ranks them in the same order
    // (as LAET's and PCE-IVFPQ's features).
    // Training (in an OpenMP loop) and the search compute them in different places, where GCC's
    // default for the runners (-ffp-contract=fast) may fuse a multiplication and an addition in one
    // and not the other: on the cluster's AMD EPYC (Zen 2) the deviation then differed in its last
    // bit for 122 of 1536 rows in an earlier check. So, as in endor_numpy.hpp, nothing is
    // fused here, and both compute the same values.
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
    inline std::array<double, 2> features(const endor::ENDORIVFSearch &scan, const endor::ENDORFeatureDistances &lift, const Ranks &ranks)
    {
        auto distance = [&](int rank) { return std::sqrt(lift.distance(scan.coarse[rank - 1])); };
        double sum = 0;
        for (int rank = 1; rank <= ranks.candidates; ++rank)
            sum += distance(rank);
        const double mean = sum / ranks.candidates;
        const int count = ranks.high - ranks.low + 1;
        double spread_mean = 0;
        for (int rank = ranks.low; rank <= ranks.high; ++rank)
            spread_mean += distance(rank);
        spread_mean /= count;
        double variance = 0;
        for (int rank = ranks.low; rank <= ranks.high; ++rank)
        {
            const double deviation = distance(rank) - spread_mean;
            variance += deviation * deviation;
        }
        return {mean > 0 ? distance(1) / mean : 0, std::sqrt(variance / count)};
    }
#pragma GCC pop_options

    // The k nearest neighbours a query needs at a target recall: ceil(target x k).
    inline int needed_neighbours(double target, int k) { return std::max(1, int(std::ceil(target * k - 1e-9))); }

    // A query's training budget: the fewest nearest lists that hold `needed` of its k nearest
    // neighbours (`row_list` gives each base row's list).
    inline int budget(const endor::ENDORIVFSearch &scan, const std::vector<int> &row_list, const int *groundtruth, int k, int needed)
    {
        std::vector<int> rank_of_list(scan.lists.size());
        for (size_t rank = 0; rank < scan.lists.size(); ++rank)
            rank_of_list[scan.lists[rank]] = int(rank);
        std::vector<int> ranks(k);
        for (int j = 0; j < k; ++j)
            ranks[j] = rank_of_list[row_list[groundtruth[j]]];
        std::nth_element(ranks.begin(), ranks.begin() + needed - 1, ranks.end());
        return ranks[needed - 1] + 1;
    }

    // N, p20 and p80 from the training budgets (nearest-rank percentiles), with at least two ranks
    // for the deviation, within the index's lists.
    inline Ranks ranks_of(std::vector<int> budgets, int lists)
    {
        endor::require(!budgets.empty() && lists >= 2, "QBAT needs training budgets and two lists");
        std::sort(budgets.begin(), budgets.end());
        auto percentile = [&](double p) { return budgets[std::clamp(int(std::ceil(p * budgets.size())) - 1, 0, int(budgets.size()) - 1)]; };
        Ranks ranks;
        ranks.low = std::min(percentile(0.2), lists - 1);
        ranks.high = std::clamp(percentile(0.8), ranks.low + 1, lists);
        ranks.candidates = std::clamp(percentile(0.99), ranks.high, lists);
        return ranks;
    }

    // QBAT's search on the shared IVF index.
    class Engine
    {
        faiss::IndexIVFFlat &ivf;
        double max_norm2;

    public:
        int cap; // the most lists a search may scan

        // One fitted model: its feature ranks and its LightGBM model, which predicts from several
        // search threads at once.
        struct Model
        {
            Ranks ranks;
            std::unique_ptr<endor::ENDORRegressionModel> booster;
        };

        Engine(faiss::IndexIVFFlat &ivf, double max_norm2, int cap) : ivf(ivf), max_norm2(max_norm2), cap(cap) {}

        // The predicted budget of a query whose centroids `scan` has ranked.
        double predict(const Model &model, const endor::ENDORIVFSearch &scan, const float *query) const
        {
            endor::ENDORFeatureDistances lift(query, ivf.d, max_norm2, scan.inner_product);
            const auto values = features(scan, lift, model.ranks);
            return model.booster->predict(values.data(), int(values.size()));
        }

        // Offline ascending grid only: retain the same scan prefix and prediction for a
        // query/k. Counts remain the work of a complete search from scratch at that budget.
        struct TuningQuery
        {
            std::unique_ptr<endor::ENDORIVFSearch> scan;
            double prediction = 0, previous_factor = 0;
            endor::ENDORResult result;
        };
        endor::ENDORResult tune(TuningQuery &state, const Model &model, const float *query, int k, double factor) const
        {
            endor::require(factor >= state.previous_factor, "QBAT tuning factors must increase");
            state.previous_factor = factor;
            if (!state.scan)
            {
                state.scan = std::make_unique<endor::ENDORIVFSearch>(ivf, query, k);
                state.prediction = predict(model, *state.scan, query);
            }
            auto &scan = *state.scan;
            const int previous = scan.scanned;
            run(scan, k, budget_of(state.prediction, factor));
            if (scan.scanned != previous || state.result.per_query_values.empty())
            {
                state.result = scan.result();
                state.result.per_query_values = {double(scan.scanned), state.prediction};
            }
            return state.result;
        }

        // One query with a factor: it scans ceil(max(1, prediction) x factor) lists, at most the
        // cap, and goes on until the top-k is full. Its per-query values are the lists scanned and
        // the prediction.
        endor::ENDORResult search(const Model &model, const float *query, int k, double factor) const
        {
            endor::ENDORIVFSearch scan(ivf, query, k);
            const double prediction = predict(model, scan, query);
            run(scan, k, budget_of(prediction, factor));
            endor::ENDORResult result = scan.result();
            result.per_query_values = {double(scan.scanned), prediction};
            return result;
        }

    private:
        int budget_of(double prediction, double factor) const { return int(std::min(double(cap), std::ceil(std::max(1.0, prediction) * factor))); }
        void run(endor::ENDORIVFSearch &scan, int k, int budget) const
        {
            while (scan.scanned < cap && (scan.scanned < budget || filled(scan) < k))
                scan.scan();
        }
        static int filled(const endor::ENDORIVFSearch &scan)
        {
            return int(std::count_if(scan.ids.begin(), scan.ids.end(), [](faiss::idx_t id) { return id >= 0; }));
        }
    };

    // The fitted model of one k and target.
    struct Fitted
    {
        endor::fs::path rows;  // the training rows: rows.csv and ranks.txt
        endor::fs::path model; // model.txt
        Ranks ranks;
        std::vector<endor::ENDORPreparationStep> steps;
    };

    // The training rows and model of one k and target, from the learning queries.
    inline Fitted fit_model(const endor::ENDOROptions &options, const endor::ENDORLoadedIndex<endor::ENDORIvfIndex> &ivf, const endor::ENDORQueries &learning, int k, double target, double max_norm2)
    {
        auto &index = *ivf.index;
        endor::ENDORPreparation fitting(options, "QBAT-IVF", "k" + endor::to_text(k) + "/target" + endor::to_text(target) + "/training");
        fitting.steps = ivf.steps;
        Fitted fitted;

        // 1. Each learning query's budget and features, in its row of rows.csv.
        fitted.rows = fitting.build("training_rows", [&](const endor::fs::path &path)
        {
            endor::require(learning.count > 1, "QBAT-IVF needs learning queries");
            const auto row_list = endor::ivf_row_lists(index);
            const int needed = needed_neighbours(target, k);
            std::vector<int> budgets(learning.count);
            endor::ENDORPreparationThreads threads(options.build_threads);
#pragma omp parallel for schedule(dynamic, 64)
            for (int i = 0; i < learning.count; ++i)
            {
                endor::ENDORIVFSearch scan(index, learning.query(i), k);
                budgets[i] = budget(scan, row_list, learning.groundtruth_of(i), k, needed);
            }
            fitted.ranks = ranks_of(budgets, int(index.nlist));
            std::vector<std::array<double, 2>> rows(learning.count);
#pragma omp parallel for schedule(dynamic, 64)
            for (int i = 0; i < learning.count; ++i)
            {
                endor::ENDORIVFSearch scan(index, learning.query(i), k);
                endor::ENDORFeatureDistances lift(learning.query(i), learning.dimension, max_norm2, scan.inner_product);
                rows[i] = features(scan, lift, fitted.ranks);
            }
            endor::fs::create_directories(path);
            std::ofstream out(path / "rows.csv");
            out << std::setprecision(17) << "nearest_over_mean,deviation,budget\n";
            for (int i = 0; i < learning.count; ++i)
                out << rows[i][0] << ',' << rows[i][1] << ',' << budgets[i] << '\n';
            std::ofstream ranks(path / "ranks.txt");
            ranks << "candidates " << fitted.ranks.candidates << "\nlow " << fitted.ranks.low << "\nhigh " << fitted.ranks.high << "\n";
            endor::require(bool(out) && bool(ranks), "Cannot write QBAT-IVF's training rows");
        });

        // 2. The model: LightGBM's quantile regression at alpha 0.5 on the two features.
        fitted.model = fitting.build("model.txt", [&](const endor::fs::path &path)
        {
            std::ifstream in(fitted.rows / "rows.csv");
            std::string line;
            std::getline(in, line);
            std::vector<double> values;
            std::vector<float> labels;
            for (char comma; std::getline(in, line);)
            {
                std::istringstream row(line);
                double nearest, deviation, label;
                row >> nearest >> comma >> deviation >> comma >> label;
                values.insert(values.end(), {nearest, deviation});
                labels.push_back(float(label));
            }
            endor::require(int(labels.size()) == learning.count, "QBAT-IVF's training rows do not match the learning queries");
            const int rounds = 100; // LightGBM's default number of rounds
            const std::string parameters = "objective=quantile alpha=0.5 verbosity=-1 deterministic=true force_col_wise=true num_threads=" + std::to_string(options.build_threads) + " num_iterations=" + std::to_string(rounds);
            endor::ENDORLightGBMDataset dataset(values.data(), int(labels.size()), 2, labels, parameters);
            endor::ENDORLightGBMTraining model(dataset, parameters);
            model.save(path, model.train(rounds));
        });
        fitted.steps = fitting.steps;
        return fitted;
    }

    // The fitted model, loaded for the search.
    inline Engine::Model load(const Fitted &fitted) { return Engine::Model{fitted.ranks, std::make_unique<endor::ENDORRegressionModel>(fitted.model.string())}; }
} // namespace qbat
