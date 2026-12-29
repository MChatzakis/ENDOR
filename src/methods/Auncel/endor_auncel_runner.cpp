// Auncel on the shared IVF index. The model and its search are in endor_auncel_model.hpp.
//
// The steps, rebuilt in a fresh work directory except the search:
//   centroid_norms.bin: distances between all IVF centroids, once per index;
//   1. fit: curves.txt, for every k, the geometric recall curves, fit on learning queries;
//   2. tune: tuning.csv, for every k and tuning target, a sweep of the scan multiplier and
//      uncertainty margin on tuning queries, which picks one setting;
//   3. evaluate: search of validation and testing queries with the setting of each evaluated
//      target. Every result also lists the tuning-only targets' sweeps (endor::merge_steps).
//
// Run: bash experiments/run_endor.sh experiments/endor.conf Auncel
#include "endor_auncel_model.hpp"
#include <optional>

#ifndef _OPENMP
#error "Auncel tuning requires the runner to compile with OpenMP enabled"
#endif
// One candidate of the tuning grid.
struct Setting
{
    double multiplier, margin;
};

int main(int argc, char **argv)
{
    endor::ENDOROptions options(argc, argv);
    ENDORDataLoader loader(options.data_dir, options.dataset, options.metric);
    auto base = loader.map_base_vectors();
    endor::ENDORScorer scorer(base, options.metric == "inner-product", options.build_threads);
    auto ivf = endor::load_ivf_index(options, *base);
    endor::ENDORQueries tuning(options, "tuning", options.tuning_queries, base->dimension);
    auto evaluation = endor::evaluation_queries(options, base->dimension);

    // Distances between every pair of IVF centroids, shared by every k and target.
    endor::ENDORPreparation geometry(options, "Auncel", "geometry");
    geometry.steps = ivf.steps;
    auto geometry_file = geometry.build("centroid_norms.bin", [&](const endor::fs::path &path)
    {
        auto distances = auncel::centroid_distances(*ivf.index, options.build_threads);
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char *>(distances.data()), distances.size() * sizeof(double));
        endor::require(bool(out), "Cannot write Auncel centroid geometry");
    });
    std::vector<double> centroid_distances(size_t(options.nlist) * options.nlist);
    endor::require(endor::fs::file_size(geometry_file) == centroid_distances.size() * sizeof(double), "Invalid Auncel geometry size");
    std::ifstream geometry_in(geometry_file, std::ios::binary);
    geometry_in.read(reinterpret_cast<char *>(centroid_distances.data()), centroid_distances.size() * sizeof(double));
    endor::require(bool(geometry_in) && std::all_of(centroid_distances.begin(), centroid_distances.end(), [](double value) { return std::isfinite(value) && value >= 0; }), "Invalid Auncel centroid geometry");

    // The candidates Auncel's searches keep, at least k (AUNCEL_MAX_TOPK in experiments/endor.conf).
    const int max_topk = options.setting_int("AUNCEL_MAX_TOPK");
    for (int k : options.k_values)
    {
        // 1. Fit the recall curves on the learning queries, loaded for this step only, with their
        // true top max(k, max_topk).
        auncel::Model model(*ivf.index, scorer.max_norm2, centroid_distances, max_topk);
        endor::ENDORPreparation fitting(options, "Auncel", "k" + endor::to_text(k) + "/training");
        fitting.steps = geometry.steps;
        endor::fs::path model_file;
        {
            endor::ENDORQueries learning(options, "learning", options.learning_queries, base->dimension, max_topk);
            model_file = fitting.build("curves.txt", [&](const endor::fs::path &path)
            {
                model.train(learning, k, options.build_threads);
                model.save(path);
            });
        }
        model.load(model_file);

        // The tuning grid (AUNCEL_* in experiments/endor.conf); the full nprobe is always in it.
        auto multiplier_list = options.setting_list<double>("AUNCEL_MULTIPLIERS");
        std::set<double> multipliers(multiplier_list.begin(), multiplier_list.end());
        multipliers.insert(double(options.nprobe));
        std::vector<Setting> settings;
        std::vector<std::string> labels;
        for (double multiplier : multipliers)
            for (double margin : options.setting_list<double>("AUNCEL_MARGINS"))
            {
                settings.push_back({multiplier, margin});
                labels.push_back("multiplier=" + endor::to_text(multiplier) + ";margin=" + endor::to_text(margin));
            }
        // One Auncel query; its per-query value is the number of lists scanned.
        // All model state is read-only during search.
        auto search = [&](const float *query, double target, const Setting &setting)
        {
            int scanned = 0;
            auto result = model.search(query, k, target, setting.multiplier, setting.margin, options.nprobe, scanned);
            result.per_query_values = {double(scanned)};
            return result;
        };
        // A search that scans all nprobe lists returns the same result for every
        // target and margin; multiplier >= nprobe always does. Reuse that endpoint
        // per tuning query. Grid workers handle distinct queries of one candidate.
        std::vector<std::optional<endor::ENDORResult>> full_scans(tuning.count);
        // Auncel's stopping decision itself uses the target, so tune its grid
        // separately for each tuning target rather than reusing another sweep.
        struct Tuned
        {
            endor::ENDORTuningTrial chosen;
            std::vector<endor::ENDORPreparationStep> steps;
        };
        std::map<double, Tuned> tuned;
        for (double target : options.tuning_target_recalls)
        {
            // 2. Tune: measure every setting on the tuning queries, at the current nprobe
            // ceiling, and choose one.
            endor::ENDORPreparation tuning_stage(options, "Auncel", "k" + endor::to_text(k) + "/target" + endor::to_text(target));
            tuning_stage.steps = fitting.steps;
            auto trials = endor::tune_grid(tuning_stage, tuning, k, labels, [&](int i, size_t candidate) -> endor::ENDORResult
            {
                auto setting = settings[candidate];
                if (setting.multiplier >= options.nprobe && full_scans[i])
                    return *full_scans[i];
                auto result = search(tuning.query(i), target, setting);
                if (result.per_query_values[0] == options.nprobe)
                    full_scans[i] = result;
                return result;
            }, options.search_threads);
            tuned[target] = {endor::select_trial(trials, target), tuning_stage.steps};
        }
        std::vector<std::vector<endor::ENDORPreparationStep>> tuning_only;
        for (double target : options.tuning_only_targets())
            tuning_only.push_back(tuned.at(target).steps);

        for (double target : options.target_recalls)
        {
            const auto &chosen = tuned.at(target).chosen;
            auto setting = settings[chosen.candidate];

            // 3. Evaluate it on the validation and testing queries.
            endor::ENDORResultInfo info{"Auncel", k, target, ivf.identity, endor::merge_steps(tuned.at(target).steps, tuning_only), {"lists_scanned"}, endor::tuned_setting({{"multiplier", setting.multiplier}, {"std_margin", setting.margin}}, chosen, target)};
            for (auto &queries : evaluation)
                endor::evaluate(options, info, queries, scorer, [&](const float *query) { return search(query, target, setting); });
        }
    }
    return 0;
}
