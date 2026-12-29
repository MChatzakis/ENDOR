// Recall, RDE and DR on hand-computed cases, and rejection of malformed base files.
#include "test_helpers.hpp"
#include <unistd.h>
int main()
{
    auto root = endor::fs::temp_directory_path() / ("endor-measures-" + std::to_string(getpid()));
    endor::fs::create_directories(root / "GLOVE1M");
    auto file = root / "GLOVE1M/base.1183514.fvecs";
    {
        std::ofstream out(file, std::ios::binary);
        for (auto vector : std::vector<std::vector<float>>{{0, 0}, {3, 4}, {6, 8}})
        {
            int dimension = 2;
            out.write((char *)&dimension, 4);
            out.write((char *)vector.data(), 8);
        }
    }
    ENDORDataLoader loader(root.string(), "GLOVE1M", "inner-product");
    auto base = loader.map_base_vectors();
    endor::ENDORScorer l2(base, false), inner_product(base, true);
    endor::ENDORScorer parallel(base, true, 4);
    endor::require(parallel.max_norm2 == inner_product.max_norm2, "Parallel maximum norm changed");
    float origin[2] = {0, 0};
    int groundtruth[2] = {1, 2};
    auto measures = l2(origin, groundtruth, 2, {1, 2});
    endor::require(measures.recall == 1 && measures.rde == 0 && measures.dr == 1, "exact L2");
    int first[1] = {1};
    measures = l2(origin, first, 1, {2});
    endor::require(measures.recall == 0 && measures.rde == 1 && measures.dr == .5, "nontrivial L2 ratios");
    // A missing result counts as |q| + M away: from (1, 0), 1 + 10 = 11. The true neighbours of
    // (1, 0) are at 1 and sqrt(20).
    float near[2] = {1, 0};
    int near_truth[2] = {0, 1};
    auto close = [](double a, double b) { return std::abs(a - b) < 1e-12; };
    double short_rde = (11 / std::sqrt(20.0) - 1) / 2, short_dr = (1 + std::sqrt(20.0)) / 12;
    measures = l2(near, near_truth, 2, {0, -1});
    endor::require(measures.recall == .5 && close(measures.rde, short_rde) && close(measures.dr, short_dr), "short result");
    measures = l2(near, near_truth, 2, {0, 0});
    endor::require(measures.recall == .5 && close(measures.rde, short_rde) && close(measures.dr, short_dr), "duplicate result");
    measures = l2(near, near_truth, 2, {});
    endor::require(measures.recall == 0 && close(measures.rde, (10 + 11 / std::sqrt(20.0) - 1) / 2) && close(measures.dr, (1 + std::sqrt(20.0)) / 22), "empty result");
    int zero[1] = {0};
    measures = l2(origin, zero, 1, {0});
    endor::require(measures.recall == 1 && measures.rde == 0 && measures.dr == 1, "returned copy of the query");
    measures = l2(origin, zero, 1, {1});
    endor::require(measures.recall == 0 && measures.rde == 5 / endor::kZeroDistance - 1 && measures.dr == 0, "missed copy of the query");
    float query[2] = {3, 4};
    int query_truth[2] = {2, 1};
    measures = inner_product(query, query_truth, 2, {2, 1});
    endor::require(measures.recall == 1 && measures.rde == 0 && measures.dr == 1, "exact MIPS");
    endor::require(inner_product.max_norm2 == 100 && std::abs(inner_product.distance(query, 2) - 5) < 1e-10, "full-base MIPS maximum norm");
    // On inner product a missing result is |q| + M = 5 + 10 away; the true neighbours are at
    // lifted distances 5 and sqrt(75).
    measures = inner_product(query, query_truth, 2, {2, -1});
    endor::require(measures.recall == .5 && close(measures.rde, (15 / std::sqrt(75.0) - 1) / 2) && close(measures.dr, (5 + std::sqrt(75.0)) / 20), "short MIPS result");
    {
        // Corrupt the second row's dimension.
        std::fstream out(file, std::ios::binary | std::ios::in | std::ios::out);
        out.seekp(12);
        int wrong = 3;
        out.write((char *)&wrong, 4);
    }
    endor::require(throws_error([&] { loader.map_base_vectors(); }), "malformed mapped row rejected");
    endor::require(throws_error([&] { loader.load_base_vectors(); }), "malformed loaded row rejected");
    {
        std::fstream out(file, std::ios::binary | std::ios::in | std::ios::out);
        out.seekp(12);
        int dimension = 2;
        float invalid = std::numeric_limits<float>::quiet_NaN();
        out.write((char *)&dimension, 4);
        out.write((char *)&invalid, 4);
    }
    endor::require(throws_error([&] { endor::ENDORScorer invalid(loader.map_base_vectors(), true, 4); }), "Parallel validation accepted a nonfinite coordinate");
    endor::fs::remove_all(root);
    std::cout << "ENDOR measure/loader checks passed\n";
}
