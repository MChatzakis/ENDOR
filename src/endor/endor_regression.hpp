#pragma once
// LightGBM regression models, through LightGBM's stable C API (which also avoids binding LAET to
// its old bundled C++ ABI):
// - ENDORLightGBMDataset and ENDORLightGBMTraining train a model in this process, as LightGBM's
//   Python package does with lgb.Dataset and lgb.train. ANNiE and LAET train with them
//   (their trainers used to run in Python, in a subprocess).
// - ENDORRegressionModel loads a saved model and predicts one row at a time (LAET's search).
#include <LightGBM/c_api.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace endor
{
    inline void lightgbm_check(int status)
    {
        if (status != 0)
            throw std::runtime_error(LGBM_GetLastError());
    }

    // LightGBM's type code for row values of type T (float or double).
    template <typename T>
    constexpr int lightgbm_type()
    {
        static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>, "LightGBM rows hold float or double");
        return std::is_same_v<T, float> ? C_API_DTYPE_FLOAT32 : C_API_DTYPE_FLOAT64;
    }

    // `rows` row-major rows of `columns` values and their labels, binned with `parameters`
    // (LightGBM's parameter string), as lgb.Dataset(rows, labels). A validation set takes the
    // training set as `reference`, as lgb.Dataset(..., reference=training), and so its bins.
    class ENDORLightGBMDataset
    {
    public:
        DatasetHandle handle = nullptr;
        template <typename T>
        ENDORLightGBMDataset(const T *values, int rows, int columns, const std::vector<float> &labels, const std::string &parameters, const ENDORLightGBMDataset *reference = nullptr)
        {
            if (rows < 1 || columns < 1 || labels.size() != size_t(rows))
                throw std::runtime_error("Invalid LightGBM training rows");
            lightgbm_check(LGBM_DatasetCreateFromMat(values, lightgbm_type<T>(), rows, columns, 1, parameters.c_str(), reference ? reference->handle : nullptr, &handle));
            lightgbm_check(LGBM_DatasetSetField(handle, "label", labels.data(), rows, C_API_DTYPE_FLOAT32));
        }
        ~ENDORLightGBMDataset()
        {
            if (handle)
                LGBM_DatasetFree(handle);
        }
        ENDORLightGBMDataset(const ENDORLightGBMDataset &) = delete;
        ENDORLightGBMDataset &operator=(const ENDORLightGBMDataset &) = delete;
    };

    // A model trained on `training` with `parameters`, as lgb.train(parameters, training,
    // valid_sets=[validation]). lgb.train builds its datasets with its parameters too, and adds
    // num_iterations (its num_boost_round) to them: pass the same string to the datasets.
    class ENDORLightGBMTraining
    {
        BoosterHandle handle_ = nullptr;

        // The validation set's first metric after the latest round.
        double validation_score() const
        {
            int count = 0, length = 0;
            lightgbm_check(LGBM_BoosterGetEvalCounts(handle_, &count));
            std::vector<double> scores(std::max(count, 1));
            lightgbm_check(LGBM_BoosterGetEval(handle_, 1, &length, scores.data()));
            if (length < 1)
                throw std::runtime_error("LightGBM validation has no metric");
            return scores[0];
        }

    public:
        ENDORLightGBMTraining(const ENDORLightGBMDataset &training, const std::string &parameters, const ENDORLightGBMDataset *validation = nullptr)
        {
            lightgbm_check(LGBM_BoosterCreate(training.handle, parameters.c_str(), &handle_));
            if (validation)
                lightgbm_check(LGBM_BoosterAddValidData(handle_, validation->handle));
        }
        ~ENDORLightGBMTraining()
        {
            if (handle_)
                LGBM_BoosterFree(handle_);
        }
        ENDORLightGBMTraining(const ENDORLightGBMTraining &) = delete;
        ENDORLightGBMTraining &operator=(const ENDORLightGBMTraining &) = delete;

        // Boosts up to `rounds` rounds and returns how many rounds the model keeps (0: all). With
        // `patience`, as lgb.train with its early_stopping(patience) callback: after every round it
        // reads the validation metric (lower is better), stops once `patience` rounds pass without
        // a strictly lower one, and keeps the rounds up to the lowest. A round that finds no split
        // adds no tree and changes no score, and neither does any later round, so training stops
        // there with the model lgb.train ends with.
        int train(int rounds, int patience = 0)
        {
            int best = 0;
            double best_score = 0;
            for (int round = 0; round < rounds; ++round)
            {
                int finished = 0;
                lightgbm_check(LGBM_BoosterUpdateOneIter(handle_, &finished));
                if (finished)
                    break;
                if (patience > 0)
                {
                    const double score = validation_score();
                    if (round == 0 || score < best_score)
                    {
                        best = round;
                        best_score = score;
                    }
                    if (round - best >= patience)
                        break;
                }
            }
            return patience > 0 ? best + 1 : 0;
        }

        // Saves the first `rounds` rounds (0: all) as lgb.train's model saves them: lgb.train
        // reloads its model from the model's text before returning it, and the reloaded model
        // writes a single-leaf tree's leaf_weight empty, where this one writes 0.
        void save(const std::filesystem::path &path, int rounds) const
        {
            int64_t length = 0;
            lightgbm_check(LGBM_BoosterSaveModelToString(handle_, 0, rounds, C_API_FEATURE_IMPORTANCE_SPLIT, 0, &length, nullptr));
            std::string text(size_t(length), '\0');
            lightgbm_check(LGBM_BoosterSaveModelToString(handle_, 0, rounds, C_API_FEATURE_IMPORTANCE_SPLIT, length, &length, text.data()));
            BoosterHandle reloaded = nullptr;
            int iterations = 0;
            lightgbm_check(LGBM_BoosterLoadModelFromString(text.c_str(), &iterations, &reloaded));
            const int status = LGBM_BoosterSaveModel(reloaded, 0, rounds, C_API_FEATURE_IMPORTANCE_SPLIT, path.c_str());
            LGBM_BoosterFree(reloaded);
            lightgbm_check(status);
        }

        // The predictions of the first `rounds` rounds for `rows` row-major rows.
        template <typename T>
        std::vector<double> predict(const T *values, int rows, int columns, int rounds) const
        {
            std::vector<double> predictions(rows);
            int64_t length = 0;
            lightgbm_check(LGBM_BoosterPredictForMat(handle_, values, lightgbm_type<T>(), rows, columns, 1, C_API_PREDICT_NORMAL, 0, rounds, "", &length, predictions.data()));
            if (length != rows)
                throw std::runtime_error("Invalid LightGBM predictions");
            return predictions;
        }

        // Each column's total split gain in the first `rounds` rounds.
        std::vector<double> gains(int columns, int rounds) const
        {
            std::vector<double> values(columns);
            lightgbm_check(LGBM_BoosterFeatureImportance(handle_, rounds, C_API_FEATURE_IMPORTANCE_GAIN, values.data()));
            return values;
        }
    };

    class ENDORRegressionModel
    {
        BoosterHandle model_ = nullptr;
        int features_ = 0;

    public:
        explicit ENDORRegressionModel(const std::string &path)
        {
            int iterations;
            lightgbm_check(LGBM_BoosterCreateFromModelfile(path.c_str(), &iterations, &model_));
            lightgbm_check(LGBM_BoosterGetNumFeature(model_, &features_));
        }
        ~ENDORRegressionModel()
        {
            if (model_)
                LGBM_BoosterFree(model_);
        }
        ENDORRegressionModel(const ENDORRegressionModel &) = delete;
        ENDORRegressionModel &operator=(const ENDORRegressionModel &) = delete;
        // One row's prediction, on the calling thread, so it counts as part of the search.
        double predict(const double *values, int features) const
        {
            if (features != features_)
                throw std::runtime_error("Regression feature count mismatch");
            int64_t count;
            double value;
            lightgbm_check(LGBM_BoosterPredictForMat(model_, values, C_API_DTYPE_FLOAT64, 1, features, 1, C_API_PREDICT_NORMAL, 0, -1, "num_threads=1", &count, &value));
            if (count != 1 || !std::isfinite(value))
                throw std::runtime_error("Invalid regression prediction");
            return value;
        }
    };
} // namespace endor
