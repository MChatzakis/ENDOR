#pragma once
// Adapted from Auncel/IVF_pro.cpp and Auncel/IndexIVF.cpp, copyright Zili
// Zhang (MIT, as stated in those files). Endor keeps angle/rank-scaling curves,
// the uncertainty margin and the scan multiplier, with the geometry of the shared index's
// metric (raw IP or L2) and bounds checks for small indexes. No testing ground truth enters
// this model.
//
// How Auncel stops: after each scanned list, it estimates how many of the current top-k are
// true top-k neighbours. A result's search ball crosses the boundaries of the next lists at
// some "angle"; curves fitted on learning queries map that angle to a "rank scaling", the
// ratio of a result's true rank to its rank among the results found. Once enough results
// look right for the target, the search fixes a budget (lists so far times a tuned
// multiplier) and stops when it has spent it. endor_auncel_runner.cpp drives this model.
#include "../../endor/endor_adaptive_ivf.hpp"
#include "../../endor/endor_tuning.hpp"

namespace auncel
{
    // One fitted point of a curve: an angle, its mean rank scaling, and that scaling's deviation.
    struct Point
    {
        double angle, scaling, deviation;
    };
    // The curve for one number of scanned lists, `probes`.
    struct Curve
    {
        int probes;
        std::vector<Point> points;
        // Replace the raw observations with their fitted points, in increasing angle.
        void fit()
        {
            std::sort(points.begin(), points.end(), [](auto a, auto b) { return a.angle > b.angle; });
            std::vector<Point> fitted;
            // Original Auncel batches 250 observations after sorting by angle.
            for (size_t begin = 0; begin < points.size(); begin += 250)
            {
                size_t end = std::min(begin + 250, points.size());
                Point mean{};
                for (size_t j = begin; j < end; ++j)
                {
                    mean.angle += points[j].angle;
                    mean.scaling += points[j].scaling;
                }
                mean.angle /= end - begin;
                mean.scaling /= end - begin;
                for (size_t j = begin; j < end; ++j)
                    mean.deviation += std::pow(points[j].scaling - mean.scaling, 2);
                mean.deviation = std::sqrt(mean.deviation / (end - begin));
                fitted.push_back(mean);
            }
            points.assign(fitted.rbegin(), fitted.rend());
        }
        // The rank scaling at an angle, raised by `margin` standard deviations.
        double predict(double angle, double margin) const
        {
            // No observations means no evidence for early stopping. The search can
            // still use Auncel's fallback after one eighth of the lists.
            if (points.empty())
                return std::numeric_limits<double>::infinity();
            auto point = std::upper_bound(points.begin(), points.end(), angle, [](double a, const Point &b) { return a < b.angle; });
            if (point != points.begin())
                --point;
            double scaling = point->scaling + margin * point->deviation;
            if (angle > points.back().angle)
            {
                if (points.back().angle <= 0)
                    return std::numeric_limits<double>::infinity();
                scaling *= angle / points.back().angle;
            }
            return scaling;
        }
    };

    // All curves, one per power of two of scanned lists up to the fallback, and the search.
    class Model
    {
        faiss::IndexIVFFlat &index;
        double max_norm2;
        std::vector<double> centroid_norms;

    public:
        // After this many lists (nlist / 8), a search fixes its budget whatever the curves say.
        int fallback;
        // The candidates a search keeps: at least this many (AUNCEL_MAX_TOPK), and at least k. Auncel
        // searches with max_topk, its ground truth's depth (100), whatever k is requested.
        int max_topk;
        std::vector<Curve> curves;
        Model(faiss::IndexIVFFlat &index, double max_norm2, const std::vector<double> &norms, int max_topk) : index(index), max_norm2(max_norm2), centroid_norms(norms), fallback(std::max<size_t>(1, index.nlist / 8)), max_topk(max_topk)
        {
            endor::require(max_topk > 0, "AUNCEL_MAX_TOPK must be positive");
            for (int probes = 1; probes <= fallback; probes *= 2)
                curves.push_back({probes, {}});
        }
        // The query's distance to the boundary between its nearest list and each of the next ones.
        std::vector<double> boundaries(const endor::ENDORIVFSearch &scan) const
        {
            std::vector<double> distances(fallback + 20, std::numeric_limits<double>::infinity());
            for (size_t j = 1; j < index.nlist && j <= distances.size(); ++j)
            {
                double norm = centroid_norms[scan.lists[0] * index.nlist + scan.lists[j]];
                if (norm <= 0)
                    continue;
                // Raw-IP partition boundaries are planes (c0-ci).x = 0. Their distance from the
                // query is its score gap divided by the normal's length. This is also valid in the
                // extra dimension of Endor's nonnegative IP lift.
                if (scan.inner_product)
                    distances[j - 1] = std::max(0.0, double(scan.coarse[0]) - scan.coarse[j]) / norm;
                // L2 boundaries bisect c0 and ci, as in Auncel: the query's distance to one is the gap
                // between its squared distances to them, divided by twice their distance.
                else
                    distances[j - 1] = std::max(0.0, double(scan.coarse[j]) - scan.coarse[0]) / (2 * norm);
            }
            return distances;
        }
        // How much a ball of `radius` crosses the boundaries of the 15 lists after the `probes` scanned.
        static double angle(double radius, const std::vector<double> &boundary, int probes)
        {
            double sum = 0;
            if (radius <= 0)
                return sum;
            for (int j = probes - 1; j < probes + 14 && j < int(boundary.size()); ++j)
                if (boundary[j] < radius)
                    sum += std::acos(std::clamp(boundary[j] / radius, 0.0, 1.0));
            return sum;
        }
        // Fit every curve. As Auncel's training (IndexIVF.cpp), each learning query is scanned with as
        // many candidates as a search keeps, max(k, max_topk). At each curve's list count, it records
        // (angle, rank scaling) for the best candidates, up to a quarter of that depth, stopping at the
        // first that is not among the true top-depth neighbours. Every k up to max_topk fits the same curves.
        void train(const endor::ENDORQueries &learning, int k, int threads = 1)
        {
            endor::require(threads > 0, "Auncel preparation threads must be positive");
            const int depth = std::max(k, max_topk);
            endor::require(learning.groundtruth_depth >= depth, "Auncel's curves need each learning query's top " + endor::to_text(depth) + " neighbours");
            for (int begin = 0; begin < learning.count; begin += threads)
            {
                int count = std::min(threads, learning.count - begin);
                std::vector<std::vector<std::vector<Point>>> observations(count, std::vector<std::vector<Point>>(curves.size()));
                endor::for_each_query(count, threads, [&](int offset)
                {
                    int i = begin + offset;
                    endor::ENDORIVFSearch scan(index, learning.query(i), depth);
                    endor::ENDORFeatureDistances lift(learning.query(i), index.d, max_norm2, scan.inner_product);
                    auto boundary = boundaries(scan);
                    std::unordered_map<int64_t, int> rank;
                    for (int j = 0; j < depth; ++j)
                        rank[learning.groundtruth_of(i)[j]] = j + 1;
                    for (size_t c = 0; c < curves.size(); ++c)
                    {
                        const auto &curve = curves[c];
                        while (scan.scanned < curve.probes)
                            scan.scan();
                        auto sorted = scan.ordered();
                        for (int j = 0; j < std::max(1, depth / 4); ++j)
                        {
                            auto found = rank.find(sorted[j].second);
                            if (found == rank.end())
                                break;
                            double radius = std::sqrt(lift.distance(sorted[j].first));
                            observations[offset][c].push_back({angle(radius, boundary, curve.probes), double(found->second) / (j + 1), 0});
                        }
                    }
                });
                // Preserve the serial insertion order, including equal-angle observations.
                for (const auto &query : observations)
                    for (size_t c = 0; c < curves.size(); ++c)
                        curves[c].points.insert(curves[c].points.end(), query[c].begin(), query[c].end());
            }
            for (auto &curve : curves)
                curve.fit();
        }
        // A text file: one block per curve, with its fitted points.
        void save(const endor::fs::path &path) const
        {
            std::ofstream out(path);
            out << std::setprecision(17) << curves.size() << '\n';
            for (const auto &curve : curves)
            {
                out << curve.probes << ' ' << curve.points.size() << '\n';
                for (auto p : curve.points)
                    out << p.angle << ' ' << p.scaling << ' ' << p.deviation << '\n';
            }
            endor::require(bool(out), "Cannot save Auncel curves");
        }
        // Read a saved model back, rejecting anything malformed.
        void load(const endor::fs::path &path)
        {
            std::ifstream in(path);
            size_t count;
            endor::require(bool(in >> count) && count == curves.size(), "Invalid Auncel curve count");
            for (auto &curve : curves)
            {
                int probes;
                endor::require(bool(in >> probes >> count) && probes == curve.probes && count <= 10000000, "Invalid Auncel curve");
                curve.points.resize(count);
                double previous = -1;
                for (auto &p : curve.points)
                {
                    endor::require(bool(in >> p.angle >> p.scaling >> p.deviation) && std::isfinite(p.angle) && std::isfinite(p.scaling) && std::isfinite(p.deviation) && p.angle >= previous && p.scaling > 0 && p.deviation >= 0, "Invalid Auncel fitted point");
                    previous = p.angle;
                }
            }
            in >> std::ws;
            endor::require(in.eof(), "Trailing Auncel model data");
        }
        // One query. `cap` limits the lists scanned, and `scanned` returns how many were. As Auncel's
        // search (IndexIVF.cpp), it keeps max(k, max_topk) candidates: the recall estimate reads their
        // best k, saturation watches the worst of all of them, and the answer is their best k.
        endor::ENDORResult search(const float *query, int k, double target, double multiplier, double margin, int cap, int &scanned) const
        {
            endor::ENDORIVFSearch scan(index, query, std::max(k, max_topk));
            endor::ENDORFeatureDistances lift(query, index.d, max_norm2, scan.inner_product);
            auto boundary = boundaries(scan);
            int budget = 0, stable = 0;
            float previous = -std::numeric_limits<float>::infinity();
            while (scan.scanned < cap)
            {
                scan.scan();
                if (!budget)
                {
                    // Use the next power-of-two training curve, as in Auncel.
                    auto curve = std::lower_bound(curves.begin(), curves.end(), scan.scanned, [](const Curve &c, int probes) { return c.probes < probes; });
                    if (curve == curves.end())
                        --curve;
                    auto sorted = scan.ordered();
                    int estimated = 0;
                    for (int j = 0; j < k && sorted[j].second >= 0; ++j)
                    {
                        double radius = std::sqrt(lift.distance(sorted[j].first));
                        double scaling = curve->predict(angle(radius, boundary, curve->probes), margin);
                        // This result's estimated true rank is within k.
                        if ((j + 1) * scaling <= k * (j + 1 == k ? 1.005 : 1.0))
                            ++estimated;
                    }
                    bool full_heap = sorted.back().second >= 0;
                    // Counts consecutive lists that did not change the worst kept candidate's score.
                    stable = full_heap && sorted.back().first == previous ? stable + 1 : 0;
                    previous = sorted.back().first;
                    bool predicted = double(estimated) / k >= target;
                    bool saturated = full_heap && stable >= std::max(1, int(target * 12));
                    // Once any of these holds, fix the budget: the lists so far times the multiplier.
                    if (predicted || saturated || scan.scanned >= fallback)
                        budget = int(std::min(double(cap), std::ceil(scan.scanned * multiplier)));
                }
                if (budget && scan.scanned >= budget)
                    break;
            }
            scanned = scan.scanned;
            auto result = scan.result();
            if (result.ids.size() > size_t(k))
                result.ids.resize(k);
            return result;
        }
    };
    // Distances between every pair of IVF centroids: query-independent geometry,
    // computed once, outside all search time.
    inline std::vector<double> centroid_distances(const faiss::IndexIVFFlat &index, int threads)
    {
        const int nlist = index.nlist, d = index.d;
        const float *values = dynamic_cast<const faiss::IndexFlat &>(*index.quantizer).get_xb();
        std::vector<double> norms(size_t(nlist) * nlist);
#pragma omp parallel for num_threads(threads)
        for (int i = 0; i < nlist; ++i)
            for (int j = 0; j < nlist; ++j)
                norms[size_t(i) * nlist + j] = std::sqrt(faiss::fvec_L2sqr(values + size_t(i) * d, values + size_t(j) * d, d));
        return norms;
    }
} // namespace auncel
