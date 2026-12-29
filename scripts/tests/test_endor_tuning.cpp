// Selection must tolerate nonmonotone candidate recall and mark unreachable
// targets. Distance work, rather than candidate order, chooses feasible ties.
#include "../../src/endor/endor_tuning.hpp"
#include "test_helpers.hpp"
#include <atomic>
int main(int argc, char **argv)
{
    std::vector<endor::ENDORTuningTrial> trials{{0, .92, 50}, {1, .8, 20}, {2, .96, 35}, {3, .9, 25}};
    endor::require(endor::select_trial(trials, .8).candidate == 1, "Wrong inexpensive feasible candidate");
    endor::require(endor::select_trial(trials, .9).candidate == 3, "Wrong recall boundary candidate");
    endor::require(endor::select_trial(trials, .95).candidate == 2, "Assumed monotone candidate recall");
    auto unreachable = endor::select_trial(trials, .99);
    endor::require(unreachable.candidate == 2 && !endor::reaches_target(unreachable, .99), "Failed to report unreachable target");
    trials.push_back({4, .96, 30});
    endor::require(endor::select_trial(trials, 1).candidate == 4, "Wrong best-recall tie breaker");
    int groundtruth[]{0, 1, 2, 3};
    endor::require(endor::recall(groundtruth, 4, {0, 0, -1, 2, 9}) == .5, "Duplicate/sentinel IDs inflate recall");
    endor::require(throws_error([] { endor::select_trial({}, .9); }), "Accepted empty grid");
    if (argc == 3)
    {
        auto settings = fixture_settings(argv[1], argv[2]);
        settings["k"] = "4";
        endor::ENDOROptions options = parse(settings);
        endor::ENDORQueries tuning(options, "tuning", 128, 16);
        std::vector<std::string> labels{"partial", "complete"};
        auto sweep = [&](int threads)
        {
            endor::ENDORPreparation preparation(options, "Test", "parallel-grid-" + endor::to_text(threads));
            size_t active = labels.size();
            std::atomic<int> completed{0}, workers{0};
            auto before_candidate = [&](size_t candidate)
            {
                endor::require(completed == int(candidate) * tuning.count, "Candidates overlapped");
                endor::require(!omp_in_parallel(), "Candidate configuration ran inside worker region");
                active = candidate;
            };
            auto search = [&](int i, size_t candidate)
            {
                endor::require(active == candidate, "Search observed the wrong candidate");
                workers.fetch_or(1 << omp_get_thread_num());
                const int *groundtruth = tuning.groundtruth_of(i);
                endor::ENDORResult result;
                result.ids.assign(groundtruth, groundtruth + (candidate ? 4 : 2));
                result.distance_count = 20 + i + candidate;
                ++completed;
                return result;
            };
            auto measured = endor::tune_grid(preparation, tuning, 4, labels, search, threads, before_candidate);
            endor::require(completed == 2 * tuning.count && workers == (1 << threads) - 1, "Did not evaluate all queries with the requested workers");
            completed = 0;
            auto repeated = endor::tune_grid(preparation, tuning, 4, labels, search, threads, before_candidate);
            endor::require(completed == 2 * tuning.count && repeated.size() == measured.size() && !preparation.steps.back().reused, "Grid was not measured afresh");
            return measured;
        };
        auto serial = sweep(1), parallel = sweep(4);
        for (size_t i = 0; i < serial.size(); ++i)
            endor::require(serial[i].recall == parallel[i].recall && serial[i].mean_distance_count == parallel[i].mean_distance_count, "Parallel reduction changed recall or work");
        endor::ENDORPreparation failed(options, "Test", "failed-parallel-grid");
        auto message = error_message([&] { endor::tune_grid(failed, tuning, 4, labels, [](int, size_t) -> endor::ENDORResult { throw std::runtime_error("worker failure"); }, 4); });
        endor::require(message == "worker failure" && !endor::fs::exists(failed.directory / "tuning.csv"), "Worker failure did not propagate or published a partial grid");
        std::cout << "Serial/parallel tuning, fresh preparation and worker-failure checks passed.\n";

        // Every tuning target gets the trial select_trial chooses, in tuned_targets.csv too.
        endor::ENDORPreparation selection(options, "Test", "tuned-targets");
        std::vector<std::string> names{"a", "b", "c", "d", "e"};
        auto chosen = endor::select_targets(selection, trials, names, {0.5, 0.9, 0.99});
        endor::require(chosen.size() == 3 && chosen.at(0.5).candidate == 1 && chosen.at(0.9).candidate == 3 && chosen.at(0.99).candidate == 4, "Wrong choice per tuning target");
        std::ifstream table(selection.directory / "tuned_targets.csv");
        std::string header, line;
        std::vector<std::string> rows;
        std::getline(table, header);
        while (std::getline(table, line))
            rows.push_back(line);
        endor::require(header == "target,candidate,recall,mean_dists,reachable,parameters" && rows.size() == 3 && rows[0].rfind("0.5,1,", 0) == 0 && rows[2].rfind("0.98999999999999999,4,", 0) == 0 && rows[2].find(",0,\"e\"") != std::string::npos, "Wrong tuned_targets.csv");
        endor::require(selection.steps.size() == 1 && selection.steps[0].step == "tuned_targets.csv", "tuned_targets.csv is not a preparation step");
        // merge_steps keeps its own steps first and adds each other step once.
        std::vector<endor::ENDORPreparationStep> own{{"index_build", "index", 1, true}, {"model.txt", "own", 2, false}};
        auto merged = endor::merge_steps(own, {{{"index_build", "index", 1, true}, {"model.txt", "other", 3, false}}, {{"model.txt", "other", 3, false}}});
        endor::require(merged.size() == 3 && merged[0].artifact == "index" && merged[1].artifact == "own" && merged[2].artifact == "other", "merge_steps repeated or dropped a step");
    }
    std::cout << "Grid selection and ID-recall tests passed.\n";
}
