// Exercise the shared evaluator through real files: repeated passes, one output
// row per query, first-pass answers, an empty answer, and JSON/CSV escaping.
#include "test_helpers.hpp"
#include <thread>

int main(int argc, char **argv)
{
    endor::require(argc == 3, "Pass fixture data and a temporary output directory");
    auto settings = fixture_settings(argv[1], argv[2]);
    settings["results_dir"] = (endor::fs::path(argv[2]) / "results").string();
    auto options = parse(settings);
    std::string special = "quotes\" backslash\\ newline\n carriage\r tab\t";
    for (char c = 0; c < 32; ++c)
        special += c;
    options.settings["escape_test"] = special;
    ENDORDataLoader loader(options.data_dir, options.dataset, options.metric);
    auto base = loader.map_base_vectors();
    endor::ENDORScorer scorer(base, true);
    endor::ENDORQueries queries(options, "validation", 2, base->dimension);
    const std::string artifact = "a\"b\\c\nd\re\tf";
    endor::ENDORResultInfo info{"Test", 10, .9, "fixture", {{"preparation", artifact, 0, false, true, true, 1}}, {}, {}};
    std::vector<double> measured(queries.count, 0);
    int calls = 0;
    endor::evaluate(options, info, queries, scorer, [&](const float *query)
    {
        auto start = endor::ENDORClock::now();
        int i = int((query - queries.vectors.data()) / queries.dimension);
        int pass = calls++ / queries.count;
        std::this_thread::sleep_for(std::chrono::milliseconds(pass == 0 ? 2 : 14));
        const int *groundtruth = queries.groundtruth_of(i);
        // The second query returns no results: the validator must rescore its empty answer.
        endor::ENDORResult result{{groundtruth, groundtruth + (i == 1 ? 0 : 10)}, uint64_t(10 + pass), {}};
        measured[i] += 1000 * endor::seconds_since(start);
        return result;
    });
    endor::require(calls == queries.count * options.num_experiments, "Wrong number of query searches");
    std::ofstream expected(endor::fs::path(argv[2]) / "expected.csv");
    expected << "latency_ms\n" << std::setprecision(17);
    for (double time : measured)
        expected << time / options.num_experiments << '\n';
    std::cout << "Repeated query passes and result writing completed.\n";
}
