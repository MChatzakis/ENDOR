#pragma once
// Grid tuning, for methods whose stopping parameters are tuned (LAET, LIRA, PCE-IVFPQ, PiP,
// PatienceEE, SPANN; Auncel and QBAT tune one grid per target): measure a finite grid of candidate
// settings on the tuning queries, once per k, then choose one candidate per recall target. A
// setting is chosen for every tuning target (options.tuning_target_recalls, TUNING_TARGET_RECALLS
// with the evaluated targets), as a deployment needs one for any target it may be asked for, and
// the evaluated targets (options.target_recalls) are searched with theirs. A runner uses it like this:
//
//     std::vector<std::string> labels = {"multiplier=1", "multiplier=2"};  // one per candidate
//     ENDORPreparation tuning_stage(options, method, "k" + to_text(k));
//     auto trials = tune_grid(tuning_stage, tuning, k, labels, search, options.search_threads);  // tuning.csv
//     auto chosen = select_targets(tuning_stage, trials, labels, options.tuning_target_recalls);  // tuned_targets.csv
//     for each target of options.target_recalls:
//         ENDORResultInfo info{..., tuned_setting({{"multiplier", value}}, chosen.at(target), target)};
//
// Every invocation measures its grid afresh. scripts/tests/test_endor_tuning.cpp checks the selection.
#include "endor_runner.hpp"

namespace endor
{
    struct ENDORTuningTrial
    {
        size_t candidate;
        double recall;              // mean ID recall over the tuning queries
        double mean_distance_count; // mean distance computations per tuning query
    };

    // Measure every candidate on every tuning query and write the measurements for inspection.
    // `search(i, candidate)` answers tuning query i with one candidate. Candidates run
    // one after another; within a candidate, `threads` (SEARCH_THREADS) queries are searched at a
    // time (for_each_query), so `search` must be safe to call from several threads.
    // `before_candidate(candidate)` runs before a candidate's searches start, for settings shared
    // by all of them.
    template <class Search>
    std::vector<ENDORTuningTrial> tune_grid(ENDORPreparation &preparation, const ENDORQueries &tuning, int k, const std::vector<std::string> &labels, Search search, int threads, const std::function<void(size_t)> &before_candidate = {})
    {
        require(!labels.empty(), "Empty tuning grid");
        require(threads > 0, "Tuning threads must be positive");
        std::vector<ENDORTuningTrial> trials;
        preparation.build("tuning.csv", [&](const fs::path &path)
        {
            std::ofstream out(path);
            out << "candidate,recall,mean_dists,parameters\n" << std::setprecision(17);
            for (size_t candidate = 0; candidate < labels.size(); ++candidate)
            {
                if (before_candidate)
                    before_candidate(candidate);
                // Each query's whole hits and distance count, so that the sums do not depend on
                // the order threads finish in.
                std::vector<uint64_t> query_hits(tuning.count), query_distances(tuning.count);
                for_each_query(tuning.count, threads, [&](int i)
                {
                    ENDORResult result = search(i, candidate);
                    query_hits[i] = std::llround(k * recall(tuning.groundtruth_of(i), k, result.ids));
                    query_distances[i] = result.distance_count;
                });
                uint64_t hits = 0, distance_count = 0;
                for (int i = 0; i < tuning.count; ++i)
                {
                    hits += query_hits[i];
                    distance_count += query_distances[i];
                }
                double mean_recall = double(hits) / (uint64_t(tuning.count) * k);
                double mean_distance_count = double(distance_count) / tuning.count;
                trials.push_back({candidate, mean_recall, mean_distance_count});
                out << candidate << ',' << mean_recall << ',' << mean_distance_count << ',' << csv_quote(labels[candidate]) << '\n';
                std::cout << "Tuning " << candidate + 1 << '/' << labels.size() << ' ' << labels[candidate] << " mean_recall=" << mean_recall << " mean_dists=" << mean_distance_count << std::endl;
            }
            require(bool(out), "Cannot write tuning sweep");
        });
        return trials;
    }

    // 1e-12 absorbs rounding in the measured mean recall.
    inline bool reaches_target(const ENDORTuningTrial &trial, double target) { return trial.recall + 1e-12 >= target; }

    // The cheapest candidate whose mean tuning recall reaches the target. If none
    // does, the candidate with the highest recall (the cheaper one on ties); its
    // result rows then report target_reachable=0.
    inline ENDORTuningTrial select_trial(const std::vector<ENDORTuningTrial> &trials, double target)
    {
        require(!trials.empty(), "No tuning trials");
        std::vector<ENDORTuningTrial> reaching;
        for (const auto &trial : trials)
            if (reaches_target(trial, target))
                reaching.push_back(trial);
        if (!reaching.empty())
            return *std::min_element(reaching.begin(), reaching.end(), [](const auto &a, const auto &b) { return a.mean_distance_count < b.mean_distance_count; });
        return *std::min_element(trials.begin(), trials.end(), [](const auto &a, const auto &b) { return a.recall != b.recall ? a.recall > b.recall : a.mean_distance_count < b.mean_distance_count; });
    }

    // The chosen trial of every target in `targets` (select_trial), written as tuned_targets.csv:
    // one row per target, with the chosen candidate's label and its tuning measurements.
    inline std::map<double, ENDORTuningTrial> select_targets(ENDORPreparation &preparation, const std::vector<ENDORTuningTrial> &trials, const std::vector<std::string> &labels, const std::vector<double> &targets)
    {
        std::map<double, ENDORTuningTrial> chosen;
        preparation.build("tuned_targets.csv", [&](const fs::path &path)
        {
            std::ofstream out(path);
            out << "target,candidate,recall,mean_dists,reachable,parameters\n" << std::setprecision(17);
            for (double target : targets)
            {
                auto trial = chosen[target] = select_trial(trials, target);
                out << target << ',' << trial.candidate << ',' << trial.recall << ',' << trial.mean_distance_count << ',' << reaches_target(trial, target) << ',' << csv_quote(labels.at(trial.candidate)) << '\n';
            }
            require(bool(out), "Cannot write tuned targets");
        });
        return chosen;
    }

    // `own` followed by the steps of `others` it does not list yet (by step and artifact). A method
    // that prepares each target on its own (Auncel, QBAT-IVF, ConANN) adds the steps of its
    // tuning-only targets (options.tuning_only_targets()) to every evaluated target's: each result
    // then lists the whole preparation the method needs to answer any tuning target. LAET merges the
    // steps of its models, one per prediction point, the same way.
    inline std::vector<ENDORPreparationStep> merge_steps(std::vector<ENDORPreparationStep> own, const std::vector<std::vector<ENDORPreparationStep>> &others)
    {
        for (const auto &steps : others)
            for (const auto &step : steps)
                if (std::none_of(own.begin(), own.end(), [&](const ENDORPreparationStep &kept) { return kept.step == step.step && kept.artifact == step.artifact; }))
                    own.push_back(step);
        return own;
    }

    // A chosen setting, followed by its tuning measurements, for ENDORResultInfo::setting.
    inline ENDORNamedValues tuned_setting(ENDORNamedValues setting, const ENDORTuningTrial &chosen, double target)
    {
        setting.push_back({"tuning_recall", chosen.recall});
        setting.push_back({"tuning_dists", chosen.mean_distance_count});
        setting.push_back({"target_reachable", reaches_target(chosen, target)});
        return setting;
    }
} // namespace endor
