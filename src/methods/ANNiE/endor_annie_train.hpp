#pragma once
// ANNiE's budget model, trained in this process: Endor's port of upstream's annie-train.py
// (Endor's annie_train_e2e.py ran it with LightGBM's Python package until 2026-11-16). One row per
// learning query: ANNiE's features at the turning point, then the query vector; its label is the
// distance work (NDC) the query needs to reach the target.
//   1. Labels at the cap (the label search gave up) are dropped, as annie-train.py drops them.
//      When fewer than two remain, the target is out of reach for (nearly) every learning query
//      and there is nothing to split: every row is kept instead, so budgets go to the cap (an
//      Endor fallback).
//   2. 10% of the rows are held out for validation: the rows scikit-learn's
//      train_test_split(test_size=0.1, random_state=36) holds out, in its order.
//   3. LightGBM fits the log of the label with annie-train.py's parameters for the loss, and stops
//      200 rounds after the lowest validation L1 error, as lightgbm.early_stopping(200); the model
//      keeps the rounds up to it.
// The split is numpy's permutation, from src/endor/endor_numpy.hpp.
#include "../../endor/endor_numpy.hpp"
#include "../../endor/endor_regression.hpp"
#include <map>

namespace annie_endor
{
    // annie-train.py's build_params(loss) as LightGBM's parameter string, and its rounds.
    inline std::pair<std::string, int> training_parameters(const std::string &loss, int threads)
    {
        std::map<std::string, std::string> parameters{{"task", "train"}, {"boosting_type", "gbdt"}, {"metric", "l1"}, {"num_leaves", "32"}, {"min_data_in_leaf", "500"}, {"boost_from_average", "true"}, {"learning_rate", "0.05"}, {"verbose", "-1"}};
        int rounds = 400;
        if (loss == "l1")
        {
            parameters["objective"] = "regression_l1";
            rounds = 10000;
        }
        else if (loss == "quant0.9" || loss == "quant0.95" || loss == "quant0.99")
        {
            parameters["objective"] = "quantile";
            parameters["alpha"] = loss.substr(5);
            parameters["num_leaves"] = "6";
            parameters["min_gain_to_split"] = loss == "quant0.99" ? "0.001" : "0.1";
            parameters["min_data_in_leaf"] = loss == "quant0.99" ? "100" : "1000";
        }
        else
            throw std::runtime_error("Unknown ANNiE loss " + loss);
        parameters["num_threads"] = std::to_string(threads);
        parameters["num_iterations"] = std::to_string(rounds);
        std::string text;
        for (const auto &[key, value] : parameters)
            text += key + "=" + value + " ";
        return {text, rounds};
    }

    // Trains the budget model on `rows` (row-major, `columns` per learning query, float or
    // double) and the queries' `labels`, with `loss` (l1, quant0.9, quant0.95 or quant0.99), and
    // saves it to `path`. Labels at `label_cap` count as capped. `names` name the columns in the log.
    template <typename T>
    void train_budget_model(const std::vector<T> &rows, int columns, const std::vector<int> &labels, int label_cap, const std::vector<std::string> &names, const std::string &loss, int threads, const endor::fs::path &path)
    {
        const int count = int(labels.size());
        endor::require(count > 0 && columns > 0 && rows.size() == size_t(count) * columns && names.size() == size_t(columns), "Invalid ANNiE training rows");

        // 1. The rows below the cap, or every row.
        std::vector<int> kept;
        for (int i = 0; i < count; ++i)
            if (labels[i] < label_cap)
                kept.push_back(i);
        int dropped = count - int(kept.size());
        if (kept.size() < 2)
        {
            std::cout << path.string() << ": " << dropped << " of " << count << " labels capped; training on all rows\n";
            kept.resize(count);
            std::iota(kept.begin(), kept.end(), 0);
            dropped = 0;
        }

        // 2. The validation rows, then the training rows, as train_test_split picks them.
        const int64_t kept_count = int64_t(kept.size());
        const int validation_count = int(std::ceil(0.1 * double(kept_count)));
        const int training_count = int(kept_count) - validation_count;
        endor::require(training_count >= 1, "ANNiE needs at least two learning queries");
        const auto order = endor::numpy_random_state_permutation(kept_count, 36);
        std::vector<T> validation_rows, training_rows;
        std::vector<float> validation_labels, training_labels;
        std::vector<int> validation_work;
        for (int64_t position = 0; position < kept_count; ++position)
        {
            const int i = kept[order[position]];
            endor::require(labels[i] > 0, "ANNiE labels must be positive");
            const bool validation = position < validation_count;
            auto &target_rows = validation ? validation_rows : training_rows;
            target_rows.insert(target_rows.end(), rows.begin() + size_t(i) * columns, rows.begin() + size_t(i + 1) * columns);
            (validation ? validation_labels : training_labels).push_back(float(std::log(double(labels[i]))));
            if (validation)
                validation_work.push_back(labels[i]);
        }

        // 3. The model.
        const auto started = endor::ENDORClock::now();
        const auto [parameters, rounds] = training_parameters(loss, threads);
        endor::ENDORLightGBMDataset training(training_rows.data(), training_count, columns, training_labels, parameters);
        endor::ENDORLightGBMDataset validation(validation_rows.data(), validation_count, columns, validation_labels, parameters, &training);
        endor::ENDORLightGBMTraining model(training, parameters, &validation);
        const int kept_rounds = model.train(rounds, 200);
        model.save(path, kept_rounds);
        const double seconds = endor::seconds_since(started);

        // annie-train.py's report: how the budgets fit the validation rows, and the top features.
        auto predictions = model.predict(validation_rows.data(), validation_count, columns, kept_rounds);
        std::vector<double> errors;
        double covered = 0;
        for (int i = 0; i < validation_count; ++i)
        {
            const double budget = std::exp(predictions[i]);
            errors.push_back(std::abs(budget / validation_work[i] - 1));
            covered += budget >= validation_work[i];
        }
        std::sort(errors.begin(), errors.end());
        const size_t middle = errors.size() / 2;
        const double median = errors.size() % 2 ? errors[middle] : (errors[middle - 1] + errors[middle]) / 2;
        const auto gains = model.gains(columns, kept_rounds);
        std::vector<int> top(columns);
        std::iota(top.begin(), top.end(), 0);
        std::stable_sort(top.begin(), top.end(), [&](int a, int b) { return gains[a] > gains[b]; });
        std::cout << path.string() << " [" << loss << "]: " << kept_count << " rows (" << dropped << " capped dropped), " << kept_rounds << " trees in " << std::fixed << std::setprecision(1) << seconds << "s; validation: median |pred/label - 1| = " << std::setprecision(3) << median << ", pred >= label for " << covered / validation_count << "; top features:";
        for (int i = 0; i < std::min(columns, 5); ++i)
            std::cout << (i ? ", " : " ") << names[top[i]];
        std::cout << std::defaultfloat << std::setprecision(6) << '\n';
    }
} // namespace annie_endor
