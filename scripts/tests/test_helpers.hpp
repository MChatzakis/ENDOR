#pragma once
// Shared test helpers: a complete runner command line for the synthetic fixture
// (tests replace or drop single options to exercise the parser), and a way to
// check that invalid input is rejected.
#include "../../src/endor/endor_runner.hpp"
#include <map>

inline std::map<std::string, std::string> fixture_settings(const std::string &data_dir, const std::string &work_dir = "work") { return {{"data_dir", data_dir}, {"dataset", "GLOVE1M"}, {"testing_workloads", "default easy medium hard veryhard veryveryhard veryveryveryhard"}, {"num_experiments", "2"}, {"k", "10"}, {"target_recalls", "0.9"}, {"tuning_target_recalls", "0.5 0.9"}, {"learning_queries", "128"}, {"tuning_queries", "128"}, {"validation_queries", "128"}, {"testing_queries", "128"}, {"M", "16"}, {"ef_construction", "100"}, {"ef_search", "500"}, {"nlist", "16"}, {"nprobe", "16"}, {"index_dir", "index"}, {"work_dir", work_dir}, {"results_dir", "results"}, {"build_threads", "1"}, {"index_threads", "1"}, {"search_threads", "1"}}; }

// `extra` adds raw arguments, such as "--setting" "NAME=value".
inline endor::ENDOROptions parse(const std::map<std::string, std::string> &settings, const std::vector<std::string> &extra = {})
{
    std::vector<std::string> arguments{"runner"};
    for (const auto &[name, value] : settings)
    {
        arguments.push_back("--" + name);
        arguments.push_back(value);
    }
    arguments.insert(arguments.end(), extra.begin(), extra.end());
    std::vector<char *> argv;
    for (auto &argument : arguments)
        argv.push_back(argument.data());
    argv.push_back(nullptr);
    return endor::ENDOROptions(int(arguments.size()), argv.data());
}

// The message of the error `action` throws, or "" if it throws none.
template <class Action>
std::string error_message(Action action)
{
    try
    {
        action();
    }
    catch (const std::exception &error)
    {
        return error.what();
    }
    return "";
}
template <class Action>
bool throws_error(Action action)
{
    return !error_message(action).empty();
}
