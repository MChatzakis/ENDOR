#pragma once
// Ada-Ef-faiss: Ada-Ef inside Faiss's own HNSW search, on the shared Faiss graph
// (endor_faiss_hnsw_search.hpp), for comparing Ada-Ef across the two HNSW backends.
//
// Ada-Ef's adaptive search (adaptiveSearchBaseLayerST in ../Ada-Ef/hnswlib/hnswalg.h) runs in two phases:
//   - statistics: with no efSearch bound, every evaluated base-layer node is a candidate, and the
//     first ADAEF_STATICS_LENGTH distances (the entry point's first) are recorded;
//   - then the query's score (ApproximatedScoreCalculator) selects an efSearch in the table of
//     the target (Sketch), at least the table's weighted-average ef, and the search goes on as an
//     ordinary HNSW search with that efSearch.
// Inside Faiss's loop, the first phase lifts Faiss's stopping rule and gives the candidate heap
// room for every node it adds, and the second resizes the heap to the chosen efSearch and applies
// the rule with it: efSearch bounds Faiss's candidate heap as it bounds hnswlib's result set.
// Ada-Ef models hnswlib's inner-product distance, 1 - q.x, so it is given 1 - q.x for Faiss's
// inner products.
//
// The table is fit as Ada-Ef fits it (EfAdapter::init and RecallEstimator::init in
// ../Ada-Ef/hnswlib/adaptive_ef.h), with Faiss searches in place of hnswlib's: the adaptive search at the
// first two efSearch values, then plain searches at larger ones. It is saved in EfAdapter's format,
// and loaded and used with Ada-Ef's own EfAdapter and Sketch.
#include "../../endor/endor_faiss_hnsw_search.hpp"
#include "../Ada-Ef/hnswlib/adaptive_ef.h"
#include <unordered_set>

namespace ada_ef_faiss
{
    using Calculator = hnswdis::ApproximatedScoreCalculator;

    // Ada-Ef's two phases as hooks of the Faiss search.
    struct Adaptive : endor::ENDORFaissPlainSearch
    {
        int floor;    // the smallest efSearch of the second phase (ef_copy)
        size_t limit; // ADAEF_STATICS_LENGTH
        const float *query;
        size_t dimension;
        const Calculator *calculator;
        hnswdis::Sketch *sketch; // nullptr: the second phase uses `floor`
        bool inner_product;
        std::vector<float> distances; // the recorded distances, as Ada-Ef models them
        bool collecting = true;
        float score = 0;
        bool stopping() const { return !collecting; }
        template <class Candidates>
        void evaluated(float distance, Candidates &candidates)
        {
            if (!collecting)
                return;
            if (distances.size() == limit)
            {
                // The statistics are complete: score the query and choose the second phase's efSearch.
                collecting = false;
                score = calculator->compute_score(query, dimension, distances.data(), distances.size());
                ef = floor;
                if (sketch)
                    ef = std::max(int(sketch->estimate_ef2(score)), floor);
                endor::resize_candidates(candidates, ef);
                return;
            }
            distances.push_back(inner_product ? 1 - distance : distance);
        }
    };

    // One adaptive search: the IDs, distance count and (as its per-query value) the query's score.
    // `floor` is the graph's default efSearch, at least k.
    inline endor::ENDORResult adaptive_search(const faiss::IndexHNSWFlat &index, const float *query, int k, size_t limit, const Calculator &calculator, hnswdis::Sketch *sketch, int floor)
    {
        Adaptive hooks;
        hooks.ef = floor;
        hooks.floor = floor;
        hooks.limit = limit;
        hooks.query = query;
        hooks.dimension = size_t(index.d);
        hooks.calculator = &calculator;
        hooks.sketch = sketch;
        hooks.inner_product = index.hnsw.is_similarity;
        // The first phase adds at most `limit` nodes, so a heap of that size never drops one.
        auto result = endor::faiss_hnsw_search(index, query, k, std::max<int>(int(limit), floor), hooks);
        result.per_query_values = {double(hooks.score)};
        return result;
    }

    // Recall as Ada-Ef's compute_recall counts it: returned IDs among the first k true neighbours.
    inline float recall_of(const endor::ENDORResult &result, const int *groundtruth, int k)
    {
        std::unordered_set<int> groundtruth_set(groundtruth, groundtruth + k);
        int correct = 0;
        for (auto id : result.ids)
            if (id >= 0 && groundtruth_set.count(int(id)))
                ++correct;
        return float(correct) / float(k);
    }

    // RecallEstimator::init: the learning queries' adaptive search at efSearch `ef`, with no sketch,
    // and the recall statistics of each score group (score, average, median, 25th and 5th
    // percentiles, count), sorted by score; `groups` gets each score's queries.
    inline std::vector<std::tuple<int, float, float, float, float, size_t>> recall_statistics(const faiss::IndexHNSWFlat &index, const endor::ENDORQueries &learning, int k, const Calculator &calculator, int ef, size_t limit, std::unordered_map<int, std::vector<int>> *groups = nullptr)
    {
        std::vector<float> scores(learning.count), recalls(learning.count);
#pragma omp parallel for schedule(static)
        for (int i = 0; i < learning.count; ++i)
        {
            auto result = adaptive_search(index, learning.query(i), k, limit, calculator, nullptr, std::max(ef, k));
            scores[i] = float(result.per_query_values[0]);
            recalls[i] = recall_of(result, learning.groundtruth_of(i), k);
        }
        std::unordered_map<int, std::vector<float>> grouped;
        for (int i = 0; i < learning.count; ++i)
        {
            int key = static_cast<int>(scores[i]);
            grouped[key].push_back(recalls[i]);
            if (groups)
                (*groups)[key].push_back(i);
        }
        std::vector<std::tuple<int, float, float, float, float, size_t>> statistics;
        for (auto &[key, value] : grouped)
        {
            float sum = std::accumulate(value.begin(), value.end(), 0.0f);
            float average = sum / value.size();
            size_t size = value.size();
            std::sort(value.begin(), value.end());
            float median = size % 2 == 0 ? (value[size / 2 - 1] + value[size / 2]) / 2.0f : value[size / 2];
            float percentile_25 = value[static_cast<size_t>(0.25 * size)];
            float percentile_5 = value[static_cast<size_t>(0.05 * size)];
            statistics.push_back({key, average, median, percentile_25, percentile_5, value.size()});
        }
        std::sort(statistics.begin(), statistics.end(), [](const auto &a, const auto &b) { return std::get<0>(a) < std::get<0>(b); });
        return statistics;
    }

    // EfAdapter::init with Faiss searches, written to `path` in EfAdapter's format.
    inline void fit_table(const faiss::IndexHNSWFlat &index, const endor::ENDORQueries &learning, int k, float expected_recall, const Calculator &calculator, size_t limit, int ef_upper_bound, const endor::fs::path &path)
    {
        // score -> {(ef, recall)}, sorted by score
        std::vector<std::pair<int, std::vector<std::pair<int, float>>>> estimators;
        auto add_ef_recall = [&](int ef, const std::vector<std::tuple<int, float, float, float, float, size_t>> &statistics)
        {
            if (estimators.empty())
            {
                for (const auto &statistic : statistics)
                    estimators.emplace_back(std::get<0>(statistic), std::vector<std::pair<int, float>>{{ef, std::get<1>(statistic)}});
                return;
            }
            endor::require(statistics.size() == estimators.size(), "Ada-Ef-faiss: score groups differ between efSearch values");
            for (size_t i = 0; i < statistics.size(); ++i)
                estimators[i].second.emplace_back(ef, std::get<1>(statistics[i]));
        };
        size_t first_ef = k;
        size_t second_ef = std::min(size_t(ef_upper_bound), std::max(first_ef + 1, static_cast<size_t>(1.5 * first_ef)));
        std::unordered_map<int, std::vector<int>> groups;
        auto first = recall_statistics(index, learning, k, calculator, int(first_ef), limit, &groups);
        add_ef_recall(int(first_ef), first);
        add_ef_recall(int(second_ef), recall_statistics(index, learning, k, calculator, int(second_ef), limit));

        // Raise each score group's efSearch until its average recall reaches the target, with plain
        // searches of that group's queries.
        for (size_t i = 0; i < estimators.size(); ++i)
        {
            int score = estimators[i].first;
            auto &ef_recall_list = estimators[i].second;
            int latest_ef = ef_recall_list[1].first;
            float latest_agg_recall = ef_recall_list[1].second;
            int ef_diff = ef_recall_list[1].first - ef_recall_list[0].first;
            float recall_diff = ef_recall_list[1].second - ef_recall_list[0].second;
            auto it = groups.find(score);
            if (it == groups.end())
                continue;
            while (expected_recall - latest_agg_recall > 1e-4f)
            {
                double proposed = recall_diff > 1e-5f ? ef_diff * double(expected_recall - latest_agg_recall) / recall_diff : std::max(latest_ef, int(k));
                ef_diff = std::max(1, int(std::min(double(ef_upper_bound), std::max(proposed, double(k) * 0.5))));
                int ef = std::min(latest_ef + ef_diff, ef_upper_bound);
                std::vector<float> recalls(it->second.size());
#pragma omp parallel for schedule(static)
                for (size_t offset = 0; offset < it->second.size(); ++offset)
                {
                    int query = it->second[offset];
                    recalls[offset] = recall_of(endor::faiss_hnsw_search(index, learning.query(query), k, ef), learning.groundtruth_of(query), k);
                }
                float sum = 0.0f;
                for (float recall : recalls)
                    sum += recall;
                float agg_recall = sum / recalls.size();
                ef_recall_list.push_back({ef, agg_recall});
                recall_diff = agg_recall - latest_agg_recall;
                latest_ef = ef;
                latest_agg_recall = agg_recall;
                if (recall_diff < 1e-5f && latest_agg_recall >= expected_recall - 1e-3f)
                    break;
                if (latest_ef == ef_upper_bound)
                    break;
            }
        }

        // The weighted average efSearch, the graph's default.
        float wae = 0.0f;
        for (size_t i = 0; i < first.size(); ++i)
        {
            size_t count = std::get<5>(first[i]);
            size_t ef = estimators[i].second.back().first;
            for (size_t j = 0; j + 1 < estimators[i].second.size(); ++j)
                if (estimators[i].second[j].second >= expected_recall)
                {
                    ef = estimators[i].second[j].first;
                    break;
                }
            wae += count * ef / (float)learning.count;
        }

        // EfAdapter::serialize's format.
        std::ofstream out(path, std::ios::binary);
        size_t size = estimators.size();
        hnswlib::writeBinaryPOD(out, size);
        for (const auto &entry : estimators)
        {
            hnswlib::writeBinaryPOD(out, entry.first);
            size_t recall_size = entry.second.size();
            hnswlib::writeBinaryPOD(out, recall_size);
            for (const auto &pair : entry.second)
            {
                hnswlib::writeBinaryPOD(out, pair.first);
                hnswlib::writeBinaryPOD(out, pair.second);
            }
        }
        hnswlib::writeBinaryPOD(out, expected_recall);
        hnswlib::writeBinaryPOD(out, wae);
        endor::require(bool(out), "Cannot write the Ada-Ef-faiss table " + path.string());
    }
} // namespace ada_ef_faiss
