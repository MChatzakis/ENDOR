#pragma once

// The benchmark's measures: how one query's returned IDs are scored against its exact
// neighbours. Every method is scored by this same code, outside its search timer.
//   - recall: the share of the first k true IDs among the first k distinct returned IDs.
//   - RDE (relative distance error): how much farther the returned neighbours are than
//     the true ones, compared rank by rank and averaged. A zero distance counts as
//     kZeroDistance, so that queries equal to a base vector have a finite RDE.
//   - DR (distance ratio): the sum of the true distances over the sum of the returned ones.
//   - A missing result (an answer with fewer than k distinct IDs) counts, for RDE and DR, as
//     the farthest distance any base vector can have from the query, |q| + M.
// RDE and DR use distances recomputed from the base vectors, never a method's own.
//
// evaluate() in src/endor/endor_runner.hpp calls the ENDORScorer once per query, and tuning
// calls recall() directly. scripts/tests/test_endor_measures.cpp checks hand-computed cases.

#include "endor_dataloader.hpp"
#include <algorithm>
#include <cmath>
#include <unordered_set>
#include <vector>

namespace endor
{
    // The distance RDE uses in place of a zero distance: far below any distance between two
    // distinct float32 vectors of the datasets (GIST1M's testing queries include copies of base
    // vectors; their nearest non-copy is at about 1).
    constexpr double kZeroDistance = 1e-10;
    // One query's scores.
    struct ENDORMeasures
    {
        double recall, rde, dr;
    };
    // The first k distinct returned IDs; -1 marks padding and is skipped.
    inline std::vector<int64_t> distinct_ids(const std::vector<int64_t> &ids, int k)
    {
        std::vector<int64_t> found;
        std::unordered_set<int64_t> seen;
        for (auto id : ids)
        {
            if (id == -1)
                continue;
            if (id < 0)
                throw std::runtime_error("Invalid returned ID");
            if (found.size() == size_t(k))
                break;
            if (seen.insert(id).second)
                found.push_back(id);
        }
        return found;
    }
    // ID recall@k, the benchmark's only recall: the share of the first k ground-truth
    // IDs among the first k distinct returned IDs. Tuning and scoring both use it.
    inline double recall(const int *groundtruth, int k, const std::vector<int64_t> &ids)
    {
        std::unordered_set<int64_t> groundtruth_set(groundtruth, groundtruth + k);
        if (groundtruth_set.size() != size_t(k))
            throw std::runtime_error("Duplicate ground truth IDs");
        int hits = 0;
        for (auto id : distinct_ids(ids, k))
            hits += groundtruth_set.count(id);
        return double(hits) / k;
    }
    // Scores one query's answer. Building an ENDORScorer reads every base vector once, to reject
    // non-finite coordinates and to find the largest norm that the inner-product lift needs.
    class ENDORScorer
    {
        std::shared_ptr<ENDORDataLoader::MappedBase> base_;
        bool inner_product_;

    public:
        double max_norm2 = 0; // the largest squared norm of a base vector
        ENDORScorer(std::shared_ptr<ENDORDataLoader::MappedBase> base, bool inner_product, int threads = 1) : base_(base), inner_product_(inner_product)
        {
            if (threads < 1)
                throw std::runtime_error("Invalid base validation thread count");
            double largest = 0;
            int invalid = 0;
            // Each row retains its serial summation order; only the exact maximum is reduced.
#pragma omp parallel for num_threads(threads) reduction(max : largest) reduction(| : invalid) schedule(static)
            for (int row = 0; row < base_->count; ++row)
            {
                double norm2 = 0;
                for (int j = 0; j < base_->dimension; ++j)
                {
                    double value = (*base_)[row][j];
                    if (!std::isfinite(value))
                        invalid = 1;
                    norm2 += value * value;
                }
                largest = std::max(largest, norm2);
            }
            if (invalid)
                throw std::runtime_error("Nonfinite base coordinate");
            max_norm2 = largest;
        }
        // The distance behind RDE and DR: Euclidean, or the Euclidean lift of inner product.
        double distance(const float *query, int64_t id) const
        {
            // For inner product use sqrt(||q||^2 + M^2 - 2 q.x), where M is the largest
            // base norm. This nonnegative Euclidean lift preserves MIPS ranking.
            const float *vector = (*base_)[id];
            double squared = inner_product_ ? max_norm2 : 0;
            for (int j = 0; j < base_->dimension; ++j)
                squared += inner_product_ ? double(query[j]) * query[j] - 2 * double(query[j]) * vector[j] : (double(query[j]) - vector[j]) * (double(query[j]) - vector[j]);
            return std::sqrt(std::max(0.0, squared));
        }
        // The measures of one query's returned IDs, given its ground truth.
        ENDORMeasures operator()(const float *query, const int *groundtruth, int k, const std::vector<int64_t> &ids) const
        {
            std::vector<double> groundtruth_distances, found;
            for (int j = 0; j < k; ++j)
                groundtruth_distances.push_back(distance(query, groundtruth[j]));
            for (auto id : distinct_ids(ids, k))
            {
                if (id >= base_->count)
                    throw std::runtime_error("Invalid returned ID");
                found.push_back(distance(query, id));
            }
            double id_recall = recall(groundtruth, k, ids);
            // A missing result (fewer than k distinct IDs) counts, for RDE and DR, as the farthest any
            // base vector can be from the query: |q| + M, M the largest base norm, which bounds both
            // the Euclidean distance and the inner-product lift. So returning any vector in its place
            // never scores worse.
            double query_norm2 = 0;
            for (int j = 0; j < base_->dimension; ++j)
                query_norm2 += double(query[j]) * query[j];
            found.resize(k, std::sqrt(query_norm2) + std::sqrt(max_norm2));
            std::sort(groundtruth_distances.begin(), groundtruth_distances.end());
            std::sort(found.begin(), found.end());
            double rde = 0, groundtruth_sum = 0, found_sum = 0;
            // A zero distance (a query equal to a base vector) counts as kZeroDistance, so a returned
            // copy has no error and a missed one a very large but finite error.
            auto nonzero = [](double d) { return d > 0 ? d : kZeroDistance; };
            for (int j = 0; j < k; ++j)
            {
                // Compare sorted distance ranks; recall above uses ID membership.
                rde += nonzero(found[j]) / nonzero(groundtruth_distances[j]) - 1;
                groundtruth_sum += groundtruth_distances[j];
                found_sum += found[j];
            }
            double infinity = std::numeric_limits<double>::infinity();
            double dr = found_sum == 0 ? (groundtruth_sum == 0 ? 1 : infinity) : groundtruth_sum / found_sum;
            return {id_recall, rde / k, dr};
        }
    };
} // namespace endor
