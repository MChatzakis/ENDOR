#pragma once
// LAET's stopping regressor, trained in this process: Endor's port of upstream's
// benchs/learned_termination/train_gbdt.py (Endor's endor_train.py ran it with LightGBM's Python
// package until 2026-11-16). LightGBM regression of each learning query's label on its features,
// with LAET's settings, deterministically.
#include "../../endor/endor_regression.hpp"
#include "../../endor/endor_runner.hpp"

namespace laet
{
    // Trains on `features`, the learning queries' feature rows (`rows` row-major rows of doubles)
    // then their labels, and saves the model to `path`: `rounds` rounds of `leaves` leaves at
    // `learning_rate` and `seed` (LAET_ROUNDS, LAET_LEAVES, LAET_LEARNING_RATE, LAET_SEED), with at
    // least `min_data_in_leaf` rows per leaf (LAET_MIN_DATA_IN_LEAF), but at most a tenth of the
    // rows, so that small fixtures still split.
    inline void train_model(const endor::fs::path &features, int rows, int threads, int rounds, int leaves, const std::string &learning_rate, int min_data_in_leaf, const std::string &seed, const endor::fs::path &path)
    {
        endor::require(std::min({threads, rounds, leaves, min_data_in_leaf}) >= 1, "LAET threads, rounds, leaves and min-data-in-leaf must be positive");
        const auto bytes = endor::fs::file_size(features);
        endor::require(rows > 0 && bytes % (sizeof(double) * rows) == 0 && bytes / (sizeof(double) * rows) >= 2, "Invalid learning features");
        std::vector<double> values(bytes / sizeof(double));
        std::ifstream in(features, std::ios::binary);
        endor::require(bool(in.read(reinterpret_cast<char *>(values.data()), bytes)), "Cannot read LAET learning features");
        for (double value : values)
            endor::require(std::isfinite(value), "Invalid learning features");
        const int columns = int(values.size() / rows) - 1;
        const std::vector<float> labels(values.end() - rows, values.end());

        const std::string parameters = "objective=regression num_leaves=" + std::to_string(leaves) + " learning_rate=" + learning_rate + " min_data_in_leaf=" + std::to_string(std::max(1, std::min(min_data_in_leaf, rows / 10))) + " verbosity=-1 seed=" + seed + " deterministic=true force_col_wise=true num_threads=" + std::to_string(threads) + " num_iterations=" + std::to_string(rounds);
        endor::ENDORLightGBMDataset dataset(values.data(), rows, columns, labels, parameters);
        endor::ENDORLightGBMTraining model(dataset, parameters);
        model.save(path, model.train(rounds));
    }
} // namespace laet
