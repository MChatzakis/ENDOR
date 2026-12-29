// src/endor/endor_numpy.hpp against values from Python (numpy 2.2.6, scikit-learn 1.5.2): its
// permutations, float32 statistics, centroid distances and StandardScaler must give Python's
// values bit for bit. scripts/tests/run_endor_integration.sh compiles it as the runners are compiled, so
// that a fused multiply-add would show.
#include "../../src/endor/endor_numpy.hpp"

// A checksum of the bits of float values: the sum of each value's bits times its position
// modulo 1000, plus one, modulo 2^61.
template <class T>
int64_t bit_checksum(const std::vector<T> &values)
{
    using Bits = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;
    unsigned __int128 sum = 0;
    for (size_t i = 0; i < values.size(); ++i)
    {
        Bits bits;
        std::memcpy(&bits, &values[i], sizeof(T));
        sum = (sum + (unsigned __int128)bits * (i % 1000 + 1)) % ((unsigned __int128)1 << 61);
    }
    return int64_t(sum);
}
int64_t order_checksum(const std::vector<int64_t> &order, size_t count)
{
    int64_t checksum = 0;
    for (size_t i = 0; i < count; ++i)
        checksum += order[i] * int64_t(i) % 1000003;
    return checksum;
}

int main()
{
    // np.random.RandomState(36).permutation(n): ANNiE's validation split.
    endor::require(endor::numpy_random_state_permutation(10, 36) == std::vector<int64_t>{3, 9, 7, 4, 8, 1, 0, 6, 2, 5}, "RandomState permutation differs from numpy's");
    auto order = endor::numpy_random_state_permutation(80000, 36);
    endor::require(order[0] == 10809 && order[1] == 59513 && order[79999] == 52136 && order_checksum(order, order.size()) == 39982230597, "RandomState permutation differs from numpy's");
    // np.random.seed(43); np.random.choice(range(100000), 1000, replace=False): LIRA's k-means sample.
    order = endor::numpy_random_state_permutation(100000, 43);
    endor::require(order[0] == 12323 && order[1] == 3341 && order[999] == 73939 && order_checksum(order, 1000) == 497658288, "RandomState choice differs from numpy's");

    // np.random.default_rng(seed).permutation(n): PCE-Net's held-out rows, with a 64-bit seed too.
    endor::require(endor::numpy_default_rng_permutation(10, 999) == std::vector<int64_t>{9, 2, 5, 7, 1, 0, 4, 8, 3, 6}, "default_rng permutation differs from numpy's");
    order = endor::numpy_default_rng_permutation(80000, 999);
    endor::require(order[0] == 7703 && order[1] == 1917 && order[79999] == 70539 && order_checksum(order, order.size()) == 40028149085, "default_rng permutation differs from numpy's");
    order = endor::numpy_default_rng_permutation(1000, (uint64_t(1) << 32) + 5);
    endor::require(order[0] == 381 && order[999] == 209, "default_rng permutation differs from numpy's for a 64-bit seed");

    // float32 mean() and std() of 20000 values, summed in numpy's blocks of 8192: a single
    // pairwise sum, a float64 sum or a running float32 sum would give other values.
    std::vector<float> values(20000);
    for (int64_t i = 0; i < int64_t(values.size()); ++i)
        values[i] = float(double(i * 65537 % 1000) / 1.3 - 50);
    auto [mean, deviation] = endor::numpy_mean_deviation(values);
    endor::require(mean == 0x1.4e3b12p+8f && deviation == 0x1.bc1d8ap+7f, "float32 mean or std differs from numpy's");

    // LIRA's utils.get_dist_cid on 2000 rows of 200 dimensions (pairwise sums split in halves) and
    // 64 centroids, then StandardScaler().fit_transform of the distances.
    const int rows = 2000, dimension = 200, centroids = 64;
    std::vector<float> x(size_t(rows) * dimension), y(size_t(centroids) * dimension), distances(size_t(rows) * centroids);
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < dimension; ++j)
            x[size_t(i) * dimension + j] = float(double((int64_t(i) * 7919 + int64_t(j) * 104729) % 1000) / 37.0 - 13.5);
    for (int c = 0; c < centroids; ++c)
        for (int j = 0; j < dimension; ++j)
            y[size_t(c) * dimension + j] = float(double((int64_t(c) * 65537 + int64_t(j) * 7) % 991) / 41.0 - 12);
    endor::numpy_centroid_distances(rows, [&](int64_t i) { return x.data() + size_t(i) * dimension; }, y.data(), centroids, dimension, distances.data());
    endor::require(bit_checksum(distances) == 72095242898927954, "Centroid distances differ from numpy's");
    endor::ENDORStandardScaler scaler;
    scaler.fit(distances.data(), rows, centroids);
    endor::require(bit_checksum(scaler.mean) == 193498267315589 && bit_checksum(scaler.scale) == 1587395298178304101, "StandardScaler's fit differs from scikit-learn's");
    scaler.transform(distances.data(), rows);
    endor::require(bit_checksum(distances) == 136563485675186518, "StandardScaler's transform differs from scikit-learn's");

    // A constant column gets scale 1.
    std::vector<float> table(5000 * 4);
    for (int i = 0; i < 5000; ++i)
    {
        table[i * 4] = float(double(i % 17) * 0.25);
        table[i * 4 + 1] = 3.25f;
        table[i * 4 + 2] = float(double(i) * 1e-3);
        table[i * 4 + 3] = float(double(int64_t(i) * 7919 % 1000) / 3.0);
    }
    scaler.fit(table.data(), 5000, 4);
    endor::require(scaler.mean == std::vector<double>{0x1.ffced916872b0p+0, 0x1.a000000000000p+1, 0x1.3fef9db22edc6p+1, 0x1.4d00000000419p+7}, "StandardScaler's means differ from scikit-learn's");
    endor::require(scaler.scale == std::vector<double>{0x1.399e99adc82f1p+0, 1.0, 0x1.718110f346641p+0, 0x1.80e6658c649bdp+6}, "StandardScaler's scales differ from scikit-learn's");
    scaler.transform(table.data(), 5000);
    endor::require(bit_checksum(table) == 15856919803094991, "StandardScaler's transform differs from scikit-learn's");

    std::cout << "numpy and scikit-learn ports: permutations, statistics, distances and scaling verified\n";
    return 0;
}
