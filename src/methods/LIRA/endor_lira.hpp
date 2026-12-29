#pragma once
// LIRA's fitting: the
// learned redundant partitions and probing model for one k, built by endor_lira_train.hpp.
// Unlike the other IVF methods, LIRA keeps its own index, since the partitions are the
// method. fit_partitions_and_model() trains them afresh for each invocation, loads them, and
// checks that every base vector is stored unchanged. search() answers one query at one
// probing threshold.
#include "../../endor/endor_tuning.hpp"
#include "endor_lira_train.hpp"
#include "src/lira.h"

namespace lira_endor
{
    // The fitted partitions and probing model of one k.
    struct Fitted
    {
        std::unique_ptr<lira::Model> model;
        std::string identity; // hashes of the base vectors and every model file
        std::vector<endor::ENDORPreparationStep> steps;
    };
    inline Fitted fit_partitions_and_model(const endor::ENDOROptions &options, const ENDORDataLoader &loader, const ENDORDataLoader::MappedBase &base, int k, const endor::ENDORQueries &learning)
    {
        // Like LIRA_largescale.py, k-means trains on a fraction of the base vectors (at least nlist,
        // for small fixtures). The probing model trains on the learning queries, labelled with
        // the partitions holding their ground-truth top-k; its labels depend on k, not on the target.
        int sample_size = std::min(base.count, std::max(int(std::lround(options.setting_real("LIRA_BASE_FRACTION") * base.count)), options.nlist));
        const std::string base_hash = endor::file_hash(loader.base_vectors_path());
        endor::ENDORPreparation fitting(options, "LIRA", "k" + endor::to_text(k) + "/training");
        // The partitions and the learning queries' scaled distances serve every k.
        endor::ENDORPreparation common(options, "LIRA", "common");
        auto inputs = common.build_shared("partition_inputs", "LIRA/" + base_hash + learning.identity, [&](const endor::fs::path &path) { prepare_partitions(base, learning, options.nlist, sample_size, options.build_threads, path); });
        fitting.steps = common.steps;
        auto directory = fitting.build("model", [&](const endor::fs::path &path) { train_model(base, options.metric, learning, k, options.nlist, sample_size, options.setting_int("LIRA_EPOCHS"), options.setting_int("LIRA_BATCH_SIZE"), options.setting("LIRA_LEARNING_RATE"), options.build_threads, inputs, path); });
        // Loading and validating the model, with its peak memory.
        endor::ENDORPeakMemory load_memory;
        auto load_start = endor::ENDORClock::now();
        Fitted fitted{std::make_unique<lira::Model>(directory.string()), base_hash, {}};
        const auto &model = *fitted.model;
        endor::require(model.d == base.dimension && model.nbkt == options.nlist && model.meta.at("metric") == options.metric && std::stoi(model.meta.at("k")) == k, "LIRA model configuration mismatch");
        for (auto name : {"meta.txt", "centroids.fbin", "scaler.bin", "mlp.bin", "partition_ids.ivecs", "partitions.faiss"})
            fitted.identity += endor::file_hash(directory / name);
        // Every base vector must be stored, unchanged, under its global row ID.
        std::vector<bool> seen(base.count, false);
        std::vector<float> vector(base.dimension);
        for (int partition = 0; partition < model.nbkt; ++partition)
            for (int64_t j = 0; j < model.partition(partition).ntotal; ++j)
            {
                int64_t row = model.global_id(partition, j);
                endor::require(row >= 0 && row < base.count, "Invalid LIRA base-row ID");
                seen[row] = true;
                model.partition(partition).reconstruct(j, vector.data());
                endor::require(!std::memcmp(vector.data(), base[row], base.dimension * sizeof(float)), "LIRA partition vector differs from base");
            }
        endor::require(std::all_of(seen.begin(), seen.end(), [](bool stored) { return stored; }), "LIRA partitions omit base vectors");
        fitting.steps.push_back({"index_load_validate", directory.string(), endor::seconds_since(load_start), false});
        fitting.steps.back().memusage = load_memory.stop();
        fitted.steps = fitting.steps;
        return fitted;
    }
    // One LIRA query at a probing threshold. Every tuning worker owns its MLP
    // and search buffers; the per-query value is the number of partitions probed.
    inline endor::ENDORResult search(const lira::Model &model, const float *query, int k, double threshold)
    {
        // Every worker must execute this declaration so its nontrivial
        // vector/hash-table members are constructed before their first use.
        thread_local lira::Workspace workspace;
        lira::SearchStats stats;
        auto ids = lira::search(model, query, k, threshold, workspace, &stats);
        // LIRA computes distances to every centroid before running its MLP.
        return endor::ENDORResult{{ids.begin(), ids.end()}, uint64_t(model.nbkt + stats.dists), {double(stats.nprobe)}};
    }
} // namespace lira_endor
