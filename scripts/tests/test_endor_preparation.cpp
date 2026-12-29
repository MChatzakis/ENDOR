// Preparation always executes; separate invocations cannot consume or overwrite
// each other's artifacts. Shared indexes remain reusable.
#include "test_helpers.hpp"
int main(int argc, char **argv)
{
    endor::require(argc == 3, "Pass fixture data and a temporary work directory");
    auto settings = fixture_settings(argv[1], argv[2]);
    auto options = parse(settings);
    endor::ENDORPreparation preparation(options, "Test", "training");
    endor::require(throws_error(
                       [&]
    {
        preparation.build("model", [&](const endor::fs::path &path)
        {
            endor::fs::create_directory(path);
            std::ofstream(path / "partial") << "incomplete";
            throw std::runtime_error("Interrupted trainer");
        });
    }),
                   "Expected interrupted preparation");
    endor::require(!endor::fs::exists(preparation.directory / "model"), "Published failed preparation");
    int builds = 0;
    auto build = [&](const endor::fs::path &path)
    {
        endor::require(!endor::fs::exists(path), "Did not remove incomplete temporary output");
        endor::fs::create_directory(path);
        std::ofstream(path / "complete") << ++builds;
    };
    auto model = preparation.build("model", build);
    std::ofstream(model / "stale") << "old";
    preparation.build("model", build);
    endor::require(builds == 2 && !preparation.steps.back().reused && !endor::fs::exists(model / "stale"), "Preparation reused an existing artifact");
    endor::require(!endor::fs::exists(model.string() + ".seconds"), "Created a preparation cache stamp");
    auto next = parse(settings);
    endor::ENDORPreparation fresh(next, "Test", "training");
    endor::require(fresh.directory != preparation.directory, "Invocations share preparation outputs");
    fresh.build("model", build);
    endor::require(builds == 3 && endor::fs::exists(model / "complete"), "New run reused or removed the old model");

    auto shared = preparation.build_shared("common", "inputs-a", build);
    auto producer = preparation.steps.back();
    endor::ENDORPreparation consumer(options, "OtherVariant", "training");
    endor::require(consumer.build_shared("common", "inputs-a", build) == shared && builds == 4 && consumer.steps.back().reused && consumer.steps.back().seconds == producer.seconds, "Shared preparation lost its identity or original cost");
    auto different = consumer.build_shared("common", "inputs-b", build);
    endor::require(different != shared && preparation.build_shared("common", "inputs-a", build) == shared, "Different dependencies overwrote a shared artifact");
    fresh.build_shared("common", "inputs-a", build);
    endor::require(builds == 6, "Preparation leaked across inputs or invocations");
    endor::require(throws_error(
                       [&]
    {
        consumer.build_shared("failed", "inputs-a", [&](const endor::fs::path &path)
        {
            std::ofstream(path) << "partial";
            throw std::runtime_error("Interrupted shared preparation");
        });
    }),
                   "Expected interrupted shared preparation");
    consumer.build_shared("failed", "inputs-a", build);
    endor::require(builds == 7 && !consumer.steps.back().reused, "Reused partial shared preparation");

    auto relative_options = parse(settings);
    relative_options.work_dir = endor::fs::relative(argv[2]).string();
    endor::ENDORPreparation relative_producer(relative_options, "Producer", "training");
    endor::ENDORPreparation relative_consumer(relative_options, "Consumer", "training");
    auto relative_artifact = relative_producer.build_shared("model", "same-inputs", build);
    endor::require(relative_consumer.build_shared("model", "same-inputs", build) == relative_artifact && relative_consumer.steps.back().artifact == relative_producer.steps.back().artifact && relative_artifact.is_absolute(), "Relative work path split a shared artifact's accounting identity");

    endor::fs::path index = options.run_directory() / "shared.index";
    int index_builds = 0;
    auto build_index = [&](const endor::fs::path &path)
    {
        std::ofstream(path) << ++index_builds;
        return 2.0;
    };
    endor::require(!endor::build_index_once(index, build_index) && endor::build_index_once(index, build_index) && index_builds == 1, "Shared index was rebuilt");

    // A rerun of the same setting writes the same result file names; an interrupted rerun must
    // leave the previous files exactly as they were.
    options.results_dir = next.results_dir = (options.run_directory() / "results").string();
    ENDORDataLoader loader(options.data_dir, options.dataset, options.metric);
    auto base = loader.map_base_vectors();
    endor::ENDORScorer scorer(base, true);
    endor::ENDORQueries queries(options, "validation", 2, base->dimension);
    endor::ENDORResultInfo info{"Test", 10, .9, "fixture", {}, {}, {}};
    int row = 0;
    endor::evaluate(options, info, queries, scorer, [&](const float *)
    {
        const int *groundtruth = queries.groundtruth_of(row++ % queries.count);
        return endor::ENDORResult{{groundtruth, groundtruth + 10}, 10, {}};
    });
    std::map<endor::fs::path, std::string> original;
    for (const auto &entry : endor::fs::recursive_directory_iterator(options.results_dir))
        if (entry.is_regular_file())
            original[entry.path()] = endor::file_hash(entry.path());
    row = 0;
    endor::require(throws_error(
                       [&]
    {
        endor::evaluate(next, info, queries, scorer, [&](const float *)
        {
            if (row == 1)
                throw std::runtime_error("Interrupted evaluation");
            const int *groundtruth = queries.groundtruth_of(row++ % queries.count);
            return endor::ENDORResult{{groundtruth, groundtruth + 10}, 10, {}};
        });
    }),
                   "Expected interrupted evaluation");
    for (const auto &[path, identity] : original)
        endor::require(endor::file_hash(path) == identity, "Rerun damaged previous results");
    std::cout << "Fresh preparation, index reuse and result isolation checks passed.\n";
}
