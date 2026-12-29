#pragma once
// numpy's random permutations and float32 sums, and scikit-learn's StandardScaler, ported exactly,
// for the trainers that replaced Python scripts: ANNiE's validation split, PCE-Net's held-out rows
// and normalization, and LIRA's k-means sample, centroid distances and their scaling. Given the
// same inputs, each returns the Python values bit for bit (numpy 2.2.6, scikit-learn 1.5.2).
// scripts/tests/test_endor_numpy.cpp checks them against values from Python.
#include "endor_runner.hpp"
#include <numeric>
#include <random>

// numpy rounds every operation on its own: the compiler must not fuse a multiplication and an
// addition into one instruction, as GCC's default for the runners (-ffp-contract=fast) allows.
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")

namespace endor
{
    // A Fisher-Yates shuffle of 0..n-1, as numpy's shuffles run it: from the last position down,
    // each swap partner drawn below or at the position from 32-bit draws, masked to the position's
    // bit width and redrawn until in range.
    template <class Draw32>
    std::vector<int64_t> numpy_shuffle(int64_t n, Draw32 next32)
    {
        require(n >= 0 && n <= int64_t(UINT32_MAX), "numpy's shuffles draw 32-bit indices");
        std::vector<int64_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        for (int64_t i = n - 1; i > 0; --i)
        {
            uint64_t mask = uint64_t(i), j;
            for (int shift : {1, 2, 4, 8, 16, 32})
                mask |= mask >> shift;
            do
                j = next32() & mask;
            while (j > uint64_t(i));
            std::swap(order[i], order[j]);
        }
        return order;
    }

    // np.random.RandomState(seed).permutation(n), which scikit-learn's train_test_split and
    // np.random.seed(seed) followed by np.random.choice(n, size, replace=False) (its first size
    // values) also draw: numpy's legacy Mersenne Twister, seeded as std::mt19937 is.
    inline std::vector<int64_t> numpy_random_state_permutation(int64_t n, uint32_t seed)
    {
        std::mt19937 random(seed);
        return numpy_shuffle(n, [&]() { return uint32_t(random()); });
    }

    // np.random.default_rng(seed).permutation(n). numpy's SeedSequence hashes the seed's 32-bit
    // words into the state of a PCG64 generator (a 128-bit LCG with the XSL-RR output), whose
    // 64-bit outputs give two 32-bit draws each, the low half first.
    inline std::vector<int64_t> numpy_default_rng_permutation(int64_t n, uint64_t seed)
    {
        // SeedSequence(seed): the seed's words, least significant first, mixed into a pool of
        // four words, from which come the eight words of the generator's state.
        std::vector<uint32_t> entropy{uint32_t(seed)};
        for (seed >>= 32; seed > 0; seed >>= 32)
            entropy.push_back(uint32_t(seed));
        uint32_t pool[4], pool_hash = 0x43b0d7e5;
        auto hash = [&](uint32_t value)
        {
            value ^= pool_hash;
            pool_hash *= 0x931e8875;
            value *= pool_hash;
            return value ^ (value >> 16);
        };
        auto mix = [](uint32_t x, uint32_t y)
        {
            uint32_t value = 0xca01f9dd * x - 0x4973f715 * y;
            return value ^ (value >> 16);
        };
        for (int i = 0; i < 4; ++i)
            pool[i] = hash(i < int(entropy.size()) ? entropy[i] : 0);
        for (int source = 0; source < 4; ++source)
            for (int target = 0; target < 4; ++target)
                if (source != target)
                    pool[target] = mix(pool[target], hash(pool[source]));
        uint32_t state_hash = 0x8b51f9dd, words[8];
        for (int i = 0; i < 8; ++i)
        {
            uint32_t value = pool[i % 4] ^ state_hash;
            state_hash *= 0x58f38ded;
            value *= state_hash;
            words[i] = value ^ (value >> 16);
        }

        // PCG64, seeded with the state's first two 64-bit words and the stream of the last two.
        using u128 = unsigned __int128;
        auto word = [&](int i) { return uint64_t(words[2 * i]) | uint64_t(words[2 * i + 1]) << 32; };
        const u128 multiplier = u128(2549297995355413924ULL) << 64 | 4865540595714422341ULL;
        const u128 increment = (u128(word(2)) << 64 | word(3)) << 1 | 1;
        u128 state = increment + (u128(word(0)) << 64 | word(1));
        state = state * multiplier + increment;
        bool has_half = false;
        uint32_t half = 0;
        return numpy_shuffle(n, [&]() -> uint32_t
        {
            if (has_half)
            {
                has_half = false;
                return half;
            }
            state = state * multiplier + increment;
            const uint64_t folded = uint64_t(state >> 64) ^ uint64_t(state);
            const unsigned rotation = unsigned(state >> 122);
            const uint64_t output = folded >> rotation | folded << ((64 - rotation) & 63);
            has_half = true;
            half = uint32_t(output >> 32);
            return uint32_t(output);
        });
    }

    // numpy's float32 sum of n contiguous values in one reduction loop: pairwise summation, eight
    // running sums in blocks of up to 128 values.
    inline float numpy_pairwise_sum(const float *values, int64_t n)
    {
        if (n < 8)
        {
            float sum = 0;
            for (int64_t i = 0; i < n; ++i)
                sum += values[i];
            return sum;
        }
        if (n <= 128)
        {
            float sums[8];
            std::copy(values, values + 8, sums);
            int64_t i = 8;
            for (; i < n - n % 8; i += 8)
                for (int j = 0; j < 8; ++j)
                    sums[j] += values[i + j];
            float sum = ((sums[0] + sums[1]) + (sums[2] + sums[3])) + ((sums[4] + sums[5]) + (sums[6] + sums[7]));
            for (; i < n; ++i)
                sum += values[i];
            return sum;
        }
        const int64_t half = n / 2 - n / 2 % 8;
        return numpy_pairwise_sum(values, half) + numpy_pairwise_sum(values + half, n - half);
    }

    // np.sum of a 1-D float32 array: numpy_pairwise_sum of each 8192 values (the reduction's
    // buffer size), added one after the other.
    inline float numpy_sum(const std::vector<float> &values)
    {
        float sum = 0;
        for (size_t start = 0; start < values.size(); start += 8192)
            sum += numpy_pairwise_sum(values.data() + start, int64_t(std::min<size_t>(8192, values.size() - start)));
        return sum;
    }

    // The float32 mean() and std() of a 1-D array: each sum divided in float64, then rounded to
    // float32.
    inline std::pair<float, float> numpy_mean_deviation(const std::vector<float> &values)
    {
        require(!values.empty(), "No values to average");
        const double count = double(values.size());
        const float mean = float(double(numpy_sum(values)) / count);
        std::vector<float> squares(values.size());
        for (size_t i = 0; i < values.size(); ++i)
        {
            const float deviation = values[i] - mean;
            squares[i] = deviation * deviation;
        }
        return {mean, std::sqrt(float(double(numpy_sum(squares)) / count))};
    }

    // np.linalg.norm(rows[:, None] - centroids, axis=2) on float32 values, as LIRA's
    // utils.get_dist_cid computes it: the squared differences of a row and a centroid, summed as
    // numpy sums one row (numpy_pairwise_sum), then the root. `row(i)` gives row i of `count`;
    // `out` gets count x centroid_count distances. Rows are independent, so threads change nothing.
    template <class Row>
    void numpy_centroid_distances(int64_t count, Row row, const float *centroids, int centroid_count, int dimension, float *out)
    {
#pragma omp parallel
        {
            std::vector<float> squares(dimension);
#pragma omp for schedule(static)
            for (int64_t i = 0; i < count; ++i)
            {
                const float *x = row(i);
                for (int c = 0; c < centroid_count; ++c)
                {
                    const float *y = centroids + size_t(c) * dimension;
                    for (int j = 0; j < dimension; ++j)
                    {
                        const float difference = x[j] - y[j];
                        squares[j] = difference * difference;
                    }
                    out[size_t(i) * centroid_count + c] = std::sqrt(numpy_pairwise_sum(squares.data(), dimension));
                }
            }
        }
    }

    // scikit-learn's StandardScaler on float32 rows. fit() computes its mean_ and scale_ in float64
    // as StandardScaler.fit does (_incremental_mean_and_var's corrected two-pass variance, each
    // column summed row after row, then scale 1 for the columns _is_constant_feature finds
    // constant); transform() is StandardScaler.transform, in float32 like its input.
    struct ENDORStandardScaler
    {
        std::vector<double> mean, scale;

        // `values`: count x columns, row-major. Columns are independent, so threads change nothing.
        void fit(const float *values, int64_t count, int columns)
        {
            require(count > 0 && columns > 0, "No values to scale");
            mean.assign(columns, 0);
            scale.assign(columns, 0);
            const double n = double(count), eps = std::numeric_limits<double>::epsilon();
            const int block = 16;
#pragma omp parallel for schedule(static)
            for (int first = 0; first < columns; first += block)
            {
                const int last = std::min(columns, first + block);
                double sums[block] = {}, corrections[block] = {}, squares[block] = {};
                for (int64_t i = 0; i < count; ++i)
                    for (int j = first; j < last; ++j)
                        sums[j - first] += double(values[size_t(i) * columns + j]);
                for (int j = first; j < last; ++j)
                    mean[j] = sums[j - first] / n;
                for (int64_t i = 0; i < count; ++i)
                    for (int j = first; j < last; ++j)
                    {
                        const double deviation = double(values[size_t(i) * columns + j]) - mean[j];
                        corrections[j - first] += deviation;
                        const double square = deviation * deviation;
                        squares[j - first] += square;
                    }
                for (int j = first; j < last; ++j)
                {
                    const double correction = corrections[j - first];
                    const double correction_square = correction * correction;
                    const double variance = (squares[j - first] - correction_square / n) / n;
                    const double bound_term = n * mean[j] * eps;
                    const double bound_square = bound_term * bound_term;
                    const double bound = n * eps * variance + bound_square;
                    scale[j] = variance <= bound ? 1.0 : std::sqrt(variance);
                }
            }
        }

        // In place, on `count` rows of the fitted width: each value less the mean, then over the
        // scale, each in float64 and rounded back to float32.
        void transform(float *values, int64_t count) const
        {
            const int columns = int(mean.size());
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < count; ++i)
                for (int j = 0; j < columns; ++j)
                {
                    float &value = values[size_t(i) * columns + j];
                    value = float(double(value) - mean[j]);
                    value = float(double(value) / scale[j]);
                }
        }
    };
} // namespace endor

#pragma GCC pop_options
