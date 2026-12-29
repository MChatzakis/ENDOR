#pragma once
// ConANN's fitting and tuning. ConANN
// stops scanning lists at a conformal threshold (lamhat), fit so that the share of missed
// neighbours stays within 1 - target. On the shared IVF, this file provides:
//   - set_score_scale(): the scale of its nonconformity scores, by the index's metric;
//   - compute_score_tables(): for every k, the score tables of the learning and tuning queries;
//   - tune_threshold(): from those tables, the threshold of one target (its regularization comes
//     from the learning table, the threshold itself from the tuning table).
// Both write to this run's work directory. The search itself is ConANN's, in its Faiss fork.
#include "../../endor/endor_ivf.hpp"
#include <random>
namespace conann
{
    using IVF = faiss::IndexIVF;

    // ConANN's nonconformity score is the k-th distance found so far over a largest distance, so that
    // it lies in [0, 1]. Set that scale on the index before computing tables or searching:
    //   - inner product: the largest base norm, for Endor's lift; the fork divides the lifted k-th
    //     distance, |q|^2 + M^2 - 2 q.x, by its largest value, (|q| + M)^2;
    //   - L2: MAX_DISTANCE, as upstream's evaluator estimates it for a prebuilt index
    //     (estimate_max_distance_from_file in conann/eval/error.cpp): twice the largest squared
    //     distance from a random base vector to 5000 random others, drawn with mt19937(1234).
    inline void set_score_scale(IVF &index, const ENDORDataLoader::MappedBase &base, double max_norm2)
    {
        if (index.metric_type == faiss::METRIC_INNER_PRODUCT)
        {
            index.mips_max_norm = std::sqrt(max_norm2);
            return;
        }
        std::mt19937 generator(1234);
        std::uniform_int_distribution<size_t> row(0, base.count - 1);
        const float *anchor = base[row(generator)];
        float largest = 0;
        for (int sample = 0; sample < 5000; ++sample)
        {
            const float *other = base[row(generator)];
            double distance = 0;
            for (int j = 0; j < base.dimension; ++j)
            {
                const double difference = anchor[j] - other[j];
                distance += difference * difference;
            }
            largest = std::max(largest, float(distance));
        }
        index.MAX_DISTANCE = largest * 2.0f;
    }

    // The score table of one query split for k, computed and loaded into the index's
    // fields: each query's scores for every probed list, and its top-k after each
    // list prefix. Tables do not depend on the recall target.
    inline void compute_score_table(IVF &index, const endor::ENDORQueries &queries, int k, int threads, endor::ENDORPreparation &stage, const std::string &name, std::vector<std::vector<float>> &scores, std::vector<std::vector<std::vector<faiss::idx_t>>> &predictions, std::vector<std::vector<float>> &features, std::vector<std::vector<faiss::idx_t>> &labels)
    {
        auto file = stage.build(name, [&](const endor::fs::path &path)
        {
            std::ofstream out(path, std::ios::binary);
            endor::require(bool(out), "Cannot open ConANN table " + path.string());
            endor::require(threads > 0, "ConANN preparation needs positive thread count");
            const auto start = endor::ENDORClock::now();
            double next_report = 30;
            std::cout << "ConANN k=" << k << ' ' << name << ": 0/" << queries.count << " queries, up to " << threads << " preparation threads" << std::endl;
            // One query per worker: retain the native single-query scoring path and
            // bound scratch tables by the preparation thread count. The index is read
            // only during scoring; Faiss statistics are already thread_local.
            for (int begin = 0; begin < queries.count; begin += threads)
            {
                const int count = std::min(threads, queries.count - begin);
                std::vector<std::vector<float>> batch_scores(count);
                std::vector<std::vector<std::vector<faiss::idx_t>>> batch_predictions(count);
                endor::for_each_query(count, count, [&](int i)
                {
                    auto [query_scores, query_predictions] = index.compute_scores({2, 0, 0}, 1, queries.query(begin + i));
                    batch_scores[i] = std::move(query_scores[0]);
                    batch_predictions[i] = std::move(query_predictions[0]);
                });
                // Only the calling thread writes, in the original query order. Worker
                // failures are rethrown before any part of this batch is written.
                for (int i = 0; i < count; ++i)
                {
                    out.write((char *)batch_scores[i].data(), index.nprobe * sizeof(float));
                    for (auto &row : batch_predictions[i])
                        out.write((char *)row.data(), k * sizeof(faiss::idx_t));
                }
                endor::require(bool(out), "Cannot save ConANN table " + path.string());
                const double elapsed = endor::seconds_since(start);
                if (elapsed >= next_report || begin + count == queries.count)
                {
                    std::cout << "ConANN k=" << k << ' ' << name << ": " << begin + count << '/' << queries.count << " queries, " << elapsed << " s" << std::endl;
                    next_report = elapsed + 30;
                }
            }
            out.close();
            endor::require(bool(out), "Cannot save ConANN table");
        });
        endor::require(endor::fs::file_size(file) == size_t(queries.count) * index.nprobe * (sizeof(float) + k * sizeof(faiss::idx_t)), "Corrupt ConANN score table");
        scores.assign(queries.count, std::vector<float>(index.nprobe));
        predictions.assign(queries.count, std::vector<std::vector<faiss::idx_t>>(index.nprobe, std::vector<faiss::idx_t>(k)));
        std::ifstream in(file, std::ios::binary);
        for (int i = 0; i < queries.count; ++i)
        {
            in.read((char *)scores[i].data(), index.nprobe * sizeof(float));
            for (auto &row : predictions[i])
                in.read((char *)row.data(), k * sizeof(faiss::idx_t));
        }
        endor::require(bool(in), "Cannot load ConANN table");
        features.assign(queries.count, {});
        labels.clear();
        for (int i = 0; i < queries.count; ++i)
            labels.emplace_back(queries.groundtruth_of(i), queries.groundtruth_of(i) + k);
    }

    // Compute both tables for k and load them into the index. ConANN's `tune_*` fields select its
    // regularization; Endor fills them from the learning split. Its `calib_*` fields
    // fit the risk threshold; Endor fills them from the tuning split.
    inline endor::ENDORPreparation compute_score_tables(const endor::ENDOROptions &options, IVF &index, const endor::ENDORQueries &learning, const endor::ENDORQueries &tuning, int k, const std::vector<endor::ENDORPreparationStep> &index_steps)
    {
        index.K = k;
        endor::ENDORPreparation tables(options, "ConANN", "k" + endor::to_text(k));
        tables.steps = index_steps;
        compute_score_table(index, learning, k, options.build_threads, tables, "learning.bin", index.tune_nonconf, index.tune_preds, index.tune_cx, index.tune_labels);
        compute_score_table(index, tuning, k, options.build_threads, tables, "tuning.bin", index.calib_nonconf, index.calib_preds, index.calib_cx, index.calib_labels);
        return tables;
    }

    // The threshold of one target, from the tables of compute_score_tables(), written to `stage`.
    // A threshold above 1 encodes the explicit full-scan fallback when the finite-sample corrected
    // risk bound is unattainable.
    inline IVF::CalibrationResults tune_threshold(const endor::ENDOROptions &options, IVF &index, endor::ENDORPreparation &stage, double target)
    {
        auto file = stage.build("target" + endor::to_text(target) + ".txt", [&](const endor::fs::path &path)
        {
            // The allowed risk: the share of true neighbours a search may miss.
            float alpha = 1 - target;
            int kreg = std::min(options.setting_int("CONANN_KREG"), options.nprobe);
            // The regularization, selected on the learning table.
            float lambda_reg = index.pick_lambda_reg(alpha, kreg);
            // The threshold itself, fit on the tuning table.
            float lamhat = index.optimization(alpha, kreg, lambda_reg, index.calib_cx, index.calib_labels, index.calib_nonconf, index.calib_preds);
            std::ofstream(path) << std::setprecision(17) << lamhat << ' ' << kreg << ' ' << lambda_reg << '\n';
        });
        IVF::CalibrationResults parameters;
        std::ifstream in(file);
        endor::require(bool(in >> parameters.lamhat >> parameters.kreg >> parameters.regLambda), "Bad tuned parameters");
        return parameters;
    }

    // Free the tables of compute_score_tables() once every target is tuned: the search reads only
    // the tuned parameters.
    inline void release_score_tables(IVF &index)
    {
        index.tune_cx = {};
        index.tune_labels = {};
        index.tune_nonconf = {};
        index.tune_preds = {};
        index.calib_cx = {};
        index.calib_labels = {};
        index.calib_nonconf = {};
        index.calib_preds = {};
    }
} // namespace conann
