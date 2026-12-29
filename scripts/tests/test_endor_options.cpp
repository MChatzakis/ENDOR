// Every runner option is required and validated, and a query split must hold
// the requested number of queries.
#include "test_helpers.hpp"
#include <iostream>

bool rejected(const std::map<std::string, std::string> &settings)
{
    return throws_error([&] { parse(settings); });
}

int main(int argc, char **argv)
{
    endor::require(argc == 3, "Pass the synthetic fixture data root and a temporary work directory");
    ENDORDataLoader quick_test(argv[1], "GLOVE10K", "inner-product");
    endor::require(quick_test.base_vectors_path() == std::string(argv[1]) + "/GLOVE10K/base.10K.fvecs" && quick_test.query_vectors_path("testing-default") == std::string(argv[1]) + "/GLOVE10K/query.10K.fvecs", "Quick-test dataset paths were misread");
    const auto valid = fixture_settings(argv[1], argv[2]);
    endor::require(!rejected(valid), "A complete valid command line was rejected");
    // Every option is required: there are no defaults.
    for (const auto &option : valid)
    {
        auto missing = valid;
        missing.erase(option.first);
        endor::require(rejected(missing), "Missing option was accepted: " + option.first);
    }
    for (const auto &[name, value] : std::vector<std::pair<std::string, std::string>>{{"testing_queries", "12junk"}, {"testing_queries", "0"}, {"validation_queries", "-1"}, {"nprobe", "1.5"}, {"k", "10 10"}, {"target_recalls", "0.95 0.95"}, {"tuning_target_recalls", "0.5 0.5"}, {"tuning_target_recalls", "1.5"}, {"tuning_target_recalls", "0"}, {"dataset", "UNKNOWN"}, {"testing_workloads", "a-b"}, {"testing_workloads", "default default"}, {"testing_workloads", ""}, {"num_experiments", "0"}, {"nprobe", "2048"}, {"ef_search", "5"}})
    {
        auto invalid = valid;
        invalid[name] = value;
        endor::require(rejected(invalid), "Invalid configuration was accepted: --" + name + " " + value);
    }
    // The tuning targets are the evaluated ones and TUNING_TARGET_RECALLS, increasing; an evaluated
    // target missing from the tuning list is added.
    auto targets = valid;
    targets["target_recalls"] = "0.9 0.7";
    targets["tuning_target_recalls"] = "0.95 0.5 0.9";
    auto tuned = parse(targets);
    endor::require(tuned.tuning_target_recalls == std::vector<double>{0.5, 0.7, 0.9, 0.95} && tuned.tuning_only_targets() == std::vector<double>{0.5, 0.95} && tuned.target_recalls == std::vector<double>{0.9, 0.7}, "Tuning targets were misread");
    endor::require(tuned.json().find("\"tuning_target_recalls\":[0.5,0.7,0.9,0.95]") != std::string::npos, "Tuning targets missing from the metadata");
    auto with_unknown = valid;
    with_unknown["unknown"] = "1";
    endor::require(rejected(with_unknown), "Unknown option was accepted");
    auto without_validation = valid;
    without_validation["validation_queries"] = "0";
    endor::require(!rejected(without_validation), "Validation queries cannot be skipped");

    // Method settings: --setting NAME=value, read by name; a missing one stops the method.
    auto with_settings = parse(valid, {"--setting", "A_LIST=1 2", "--setting", "A_REAL=0.5"});
    endor::require(with_settings.setting_list<int>("A_LIST") == std::vector<int>{1, 2} && with_settings.setting_real("A_REAL") == 0.5 && with_settings.metric == "inner-product", "Settings or the dataset's metric were misread");
    endor::require(throws_error([&] { with_settings.setting("MISSING"); }), "A missing setting was accepted");
    endor::require(throws_error([&] { with_settings.setting_int("A_REAL"); }), "An invalid setting was accepted");
    endor::require(throws_error([&] { parse(valid, {"--setting", "A=1", "--setting", "A=2"}); }), "A repeated setting was accepted");
    endor::require(throws_error([&] { parse(valid, {"--setting", "NOVALUE"}); }), "A setting without a value was accepted");

    auto options = parse(valid);
    endor::ENDORQueries complete(options, "testing", 128, 16);
    endor::require(complete.count == 128 && complete.name == "testing-default", "Valid query count rejected");
    endor::require(throws_error([&] { endor::ENDORQueries excessive(options, "testing", 129, 16); }), "Query count was silently truncated");
    auto sets = endor::evaluation_queries(options, 16);
    std::vector<std::string> names;
    for (const auto &queries : sets)
        names.push_back(queries.name);
    endor::require(names == std::vector<std::string>{"validation-default", "testing-default", "testing-easy", "testing-medium", "testing-hard", "testing-veryhard", "testing-veryveryhard", "testing-veryveryveryhard"}, "Evaluation did not include every workload");
    endor::ENDORQueries learning(options, "learning", 128, 16), tuning(options, "tuning", 128, 16);
    endor::require(learning.name == "learning-default" && tuning.name == "tuning-default", "Preparation used generated queries");

    // Existing datasets are filtered at read time; original row IDs and matching
    // ground truth remain intact. Use a private copy to inject cross-split overlaps.
    auto root = options.run_directory() / "data";
    endor::fs::create_directories(root);
    endor::fs::copy(endor::fs::path(argv[1]) / "GLOVE1M", root / "GLOVE1M", endor::fs::copy_options::recursive);
    auto copied = valid;
    copied["data_dir"] = root.string();
    auto filtered = parse(copied);
    ENDORDataLoader loader(root.string(), "GLOVE1M", "inner-product");
    auto replace = [&](const std::string &split, int row, const float *query)
    {
        std::fstream file(loader.query_vectors_path(split), std::ios::binary | std::ios::in | std::ios::out);
        file.seekp((row * 17 + 1) * sizeof(float));
        file.write(reinterpret_cast<const char *>(query), 16 * sizeof(float));
        endor::require(bool(file), "Cannot inject overlapping query");
    };
    replace("tuning-default", 0, learning.query(1));
    replace("validation-default", 0, learning.query(0));
    replace("validation-default", 1, tuning.query(1));
    replace("testing-default", 0, learning.query(0));
    replace("testing-default", 1, tuning.query(1));
    replace("testing-default", 2, sets[0].query(2));
    replace("testing-hard", 0, learning.query(0));
    endor::ENDORQueries clean_tuning(filtered, "tuning", 128, 16), clean_validation(filtered, "validation", 128, 16);
    endor::ENDORQueries clean_testing(filtered, "testing", 128, 16), clean_hard(filtered, "testing-hard", 128, 16);
    endor::require(clean_tuning.count == 127 && clean_tuning.rows.front() == 1 && clean_validation.count == 126 && clean_validation.rows.front() == 2 && clean_testing.count == 125 && clean_testing.rows.front() == 3 && clean_hard.count == 127 && clean_hard.rows.front() == 1, "Cross-split overlap filtering failed");
    endor::require(std::equal(clean_testing.groundtruth_of(0), clean_testing.groundtruth_of(0) + 10, complete.groundtruth_of(3)), "Filtered queries lost their ground-truth row alignment");
    // Cached earlier splits must be invalidated if their file contents change.
    replace("learning-default", 3, clean_testing.query(0));
    endor::ENDORQueries updated(filtered, "testing", 128, 16);
    endor::require(updated.count == clean_testing.count - 1 && updated.rows.front() != clean_testing.rows.front(), "Overlap cache used stale preparation vectors");
    endor::fs::remove(loader.query_vectors_path("testing-hard"));
    endor::fs::remove(loader.groundtruth_path("testing-hard"));
    std::vector<std::string> remaining;
    for (const auto &queries : endor::evaluation_queries(filtered, 16))
        remaining.push_back(queries.name);
    endor::require(remaining == std::vector<std::string>{"validation-default", "testing-default", "testing-easy", "testing-medium", "testing-veryhard", "testing-veryveryhard", "testing-veryveryveryhard"}, "Absent generated workload was not skipped");
    endor::fs::remove(loader.groundtruth_path("testing-medium"));
    endor::require(throws_error([&] { endor::evaluation_queries(filtered, 16); }), "Incomplete workload was silently skipped");
    std::cout << "Configuration, workload routing, overlap filtering and query-count checks passed\n";
}
