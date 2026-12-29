#pragma once
// The code every Endor runner shares. A runner is one program that does all the work of
// one method on one dataset: experiments/run_endor.sh starts it with the options of
// experiments/runner_options.sh, and its main() usually reads like this:
//
//     ENDOROptions options(argc, argv);               // the command line, all of it required
//     ENDORDataLoader loader(...);                    // the data files (endor_dataloader.hpp)
//     ENDORScorer scorer(...);                        // the measures (endor.hpp)
//     auto index = load_ivf_index(...);               // or endor_hnsw.hpp, endor_faiss_hnsw.hpp
//     ENDORQueries tuning(options, "tuning", ...);    // one query split with its ground truth
//     for each k:
//         {
//             // 1. Fit on the learning queries: models, curves or tables (method functions fit_*).
//             ENDORQueries learning(options, "learning", ...);
//             ENDORPreparation fitting(options, method, "k" + to_text(k) + "/training");
//             auto model = fitting.build("model.txt", ...);
//             // 2. Tune on the tuning queries: one setting per target (tune_grid, or tune_*).
//             auto trials = tune_grid(...);
//             chosen = select_trial(trials, target), for each target;
//         }   // the learning queries and every other preparation-only data are released here
//         for each target:
//             // 3. Evaluate its setting on the validation and testing queries.
//             evaluate(options, info, queries, scorer, search);  // times every query
//
// Release what only preparation needs before evaluating: evaluate() reports the process's peak
// memory (memusage), which should hold only what answering queries needs. The tuning queries
// (at most a few MB) may stay loaded.
//
// A method may skip a phase: Quake fits and tunes nothing, PiP and REM only tune, and
// Ada-Ef, ANNiE and DARTH+ only fit. Method-specific fitting, tuning and search stay in
// src/methods/<method>/, named after their phase: fit_* for the learning queries, tune_* for
// the tuning queries. To write a new runner, start from the closest existing one (README,
// "Adding a method").
// To write a new runner, start from the closest existing one (README, "Adding a method").
#include "endor.hpp"
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <omp.h>
// Runners search several queries at a time with OpenMP (for_each_query below). Without
// -fopenmp the parallel loops would silently run on one thread, so refuse to build.
#ifndef _OPENMP
#error "Endor runners need OpenMP: link the target with OpenMP::OpenMP_CXX"
#endif
#include <malloc.h>
#include <set>
#include <sstream>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
// A hash of the runner's source files, set by endor_executable() in
// src/endor/endor_build.cmake. It identifies the code in result metadata and file names.
// Programs built without CMake,
// like the unit tests, get this placeholder.
#ifndef ENDOR_SOURCE_ID
#define ENDOR_SOURCE_ID "unconfigured-build"
#endif
// The index builder (src/endor/index_builder), which builds a missing shared index; also
// set by endor_executable(). Programs built without CMake look for it on the PATH.
#ifndef ENDOR_INDEX_BUILDER
#define ENDOR_INDEX_BUILDER "endor_build_index"
#endif
namespace endor
{
    namespace fs = std::filesystem;
    using ENDORClock = std::chrono::steady_clock;

    inline double seconds_since(ENDORClock::time_point start) { return std::chrono::duration<double>(ENDORClock::now() - start).count(); }
    // Stop the run with this message if a check fails: no runner catches the error, so the
    // program ends and prints it.
    inline void require(bool condition, const std::string &message)
    {
        if (!condition)
            throw std::runtime_error(message);
    }
    // A number as short text, for file names and reporting: 0.8, not 0.800000.
    inline std::string to_text(double value)
    {
        std::ostringstream text;
        text << std::setprecision(10) << value;
        return text.str();
    }
    // JSON strings escape all control characters; CSV fields double embedded quotes.
    inline std::string json_quote(const std::string &text)
    {
        std::string quoted = "\"";
        const char *hex = "0123456789abcdef";
        for (unsigned char c : text)
        {
            if (c == '"' || c == '\\')
            {
                quoted += '\\';
                quoted += c;
            }
            else if (c < 0x20)
            {
                quoted += "\\u00";
                quoted += hex[c >> 4];
                quoted += hex[c & 15];
            }
            else
            {
                quoted += c;
            }
        }
        return quoted + '"';
    }
    inline std::string csv_quote(const std::string &text)
    {
        std::string quoted = "\"";
        for (char c : text)
        {
            if (c == '"')
                quoted += '"';
            quoted += c;
        }
        return quoted + '"';
    }
    // A file's identity is a hash of its contents only, so copying, moving or
    // touching it preserves its provenance identity. Large files (indexes, base vectors) are hashed
    // once per process; path, size and modification time recognise repeat calls.
    inline std::string file_hash(const fs::path &path)
    {
        std::string seen = fs::canonical(path).string() + ":" + std::to_string(fs::file_size(path)) + ":" + std::to_string(fs::last_write_time(path).time_since_epoch().count());
        static std::map<std::string, std::string> hashed;
        if (hashed.count(seen))
            return hashed[seen];
        std::ifstream file(path, std::ios::binary);
        require(bool(file), "Cannot hash " + path.string());
        uint64_t hash = 14695981039346656037ULL;
        char buffer[65536];
        while (file)
        {
            file.read(buffer, sizeof(buffer));
            for (std::streamsize i = 0; i < file.gcount(); ++i)
            {
                hash ^= static_cast<unsigned char>(buffer[i]);
                hash *= 1099511628211ULL;
            }
        }
        require(file.eof(), "Failed reading " + path.string());
        std::ostringstream hex;
        hex << std::hex << hash;
        return hashed[seen] = "fnv1a64=" + hex.str();
    }

    // Parsers for option values: the whole text must be valid, so "10x" is an error.
    inline int parse_int(const std::string &text)
    {
        size_t used = 0;
        int value = std::stoi(text, &used);
        require(used == text.size(), "Invalid integer: " + text);
        return value;
    }
    inline double parse_real(const std::string &text)
    {
        size_t used = 0;
        double value = std::stod(text, &used);
        require(used == text.size(), "Invalid number: " + text);
        return value;
    }
    // A space-separated list, such as "10 100 250".
    template <class T>
    std::vector<T> parse_list(const std::string &text)
    {
        std::vector<T> values;
        std::istringstream items(text);
        T value;
        while (items >> value)
            values.push_back(value);
        require(items.eof(), "Invalid list: " + text);
        return values;
    }

    // The runner's command line, read and checked once at startup.
    // A method's own setting needs nothing here: add it to METHOD_SETTINGS in
    // experiments/endor.conf and read it with setting_int(), setting_real() or setting_list().
    // To add another option: pass it in experiments/runner_options.sh, add a member below, take
    // it in the constructor, and write it in json() so that it reaches the result metadata and
    // file names. scripts/tests/test_helpers.hpp lists those options too.
    struct ENDOROptions
    {
        // Every option is required: experiments/run_endor.sh passes the experiment
        // config, and there are no defaults here that could silently differ from it.
        std::string data_dir, dataset, index_dir, work_dir, results_dir;
        std::vector<std::string> testing_workloads;
        std::string metric; // the dataset's, from ENDORDataLoader's table
        std::vector<int> k_values;
        std::vector<double> target_recalls; // the targets evaluated (TARGET_RECALLS)
        // The targets a method with a per-target setting prepares (TUNING_TARGET_RECALLS with
        // target_recalls added), in increasing order: a deployment needs a setting for every target
        // it may be asked for, not only the evaluated ones. Methods without one ignore them.
        std::vector<double> tuning_target_recalls;
        int learning_queries, tuning_queries, validation_queries, testing_queries;
        int num_experiments;
        int M, ef_construction, ef_search, nlist, nprobe, build_threads;
        int index_threads; // the threads that build a missing shared index (INDEX_THREADS)
        // The queries searched at the same time (SEARCH_THREADS), by evaluate() and the tuning
        // sweeps. Each search itself runs on one thread.
        int search_threads;
        std::map<std::string, std::string> settings; // METHOD_SETTINGS, from repeated --setting NAME=value
        std::shared_ptr<ENDORDataLoader::QueryOverlapCache> query_overlap = std::make_shared<ENDORDataLoader::QueryOverlapCache>();
        std::string command; // the runner's command line, for the result metadata

        ENDOROptions(int argc, char **argv)
        {
            for (int i = 0; i < argc; ++i)
                command += json_quote(argv[i]) + " ";
            // Read the "--name value" pairs, then take each option by name.
            std::map<std::string, std::string> given;
            for (int i = 1; i < argc; i += 2)
            {
                std::string name = argv[i];
                require(name.rfind("--", 0) == 0 && i + 1 < argc, "Expected --name value pairs, got " + name);
                if (name == "--setting")
                {
                    std::string pair = argv[i + 1];
                    size_t equals = pair.find('=');
                    require(equals != std::string::npos && equals > 0, "Expected --setting NAME=value, got " + pair);
                    require(settings.emplace(pair.substr(0, equals), pair.substr(equals + 1)).second, "Repeated setting " + pair.substr(0, equals));
                    continue;
                }
                require(given.emplace(name.substr(2), argv[i + 1]).second, "Repeated option " + name);
            }
            auto take = [&](const std::string &name)
            {
                require(given.count(name), "Missing option --" + name);
                std::string value = given[name];
                given.erase(name);
                return value;
            };
            data_dir = take("data_dir");
            dataset = take("dataset");
            metric = ENDORDataLoader::dataset_metric(dataset); // rejects unknown datasets
            testing_workloads = parse_list<std::string>(take("testing_workloads"));
            k_values = parse_list<int>(take("k"));
            target_recalls = parse_list<double>(take("target_recalls"));
            tuning_target_recalls = parse_list<double>(take("tuning_target_recalls"));
            learning_queries = parse_int(take("learning_queries"));
            tuning_queries = parse_int(take("tuning_queries"));
            validation_queries = parse_int(take("validation_queries"));
            testing_queries = parse_int(take("testing_queries"));
            num_experiments = parse_int(take("num_experiments"));
            M = parse_int(take("M"));
            ef_construction = parse_int(take("ef_construction"));
            ef_search = parse_int(take("ef_search"));
            nlist = parse_int(take("nlist"));
            nprobe = parse_int(take("nprobe"));
            index_dir = take("index_dir");
            work_dir = take("work_dir");
            results_dir = take("results_dir");
            build_threads = parse_int(take("build_threads"));
            index_threads = parse_int(take("index_threads"));
            search_threads = parse_int(take("search_threads"));
            require(given.empty(), "Unknown option --" + (given.empty() ? "" : given.begin()->first));

            require(!testing_workloads.empty(), "No testing workloads");
            for (const auto &workload : testing_workloads)
                require(workload == "default" || workload == "easy" || workload == "medium" || workload == "hard" || workload == "veryhard" || workload == "veryveryhard" || workload == "veryveryveryhard", "Unknown testing workload: " + workload);
            require(std::set<std::string>(testing_workloads.begin(), testing_workloads.end()).size() == testing_workloads.size(), "Duplicate testing workloads");
            require(num_experiments > 0, "num_experiments must be positive");
            require(build_threads > 0 && index_threads > 0 && search_threads > 0 && learning_queries >= 0 && tuning_queries > 0 && validation_queries >= 0 && testing_queries > 0, "Query counts and threads must be positive (learning and validation may be 0)");
            require(M > 1 && ef_construction >= M && nlist > 1 && nprobe > 0 && nprobe <= nlist, "Invalid index/search parameters");
            require(!k_values.empty() && !target_recalls.empty(), "Empty sweep");
            // The ground truth files hold 5000 neighbours per query.
            for (int k : k_values)
                require(k > 0 && k <= 5000 && k <= ef_search, "Invalid k or ef_search < k");
            for (double target : target_recalls)
                require(std::isfinite(target) && target > 0 && target <= 1, "Target recall must be in (0,1]");
            for (double target : tuning_target_recalls)
                require(std::isfinite(target) && target > 0 && target <= 1, "Tuning target recall must be in (0,1]");
            require(std::set<double>(tuning_target_recalls.begin(), tuning_target_recalls.end()).size() == tuning_target_recalls.size(), "Duplicate tuning recall targets");
            require(std::set<int>(k_values.begin(), k_values.end()).size() == k_values.size(), "Duplicate k values");
            require(std::set<double>(target_recalls.begin(), target_recalls.end()).size() == target_recalls.size(), "Duplicate recall targets");
            // Every evaluated target is tuned too.
            std::set<double> tuned(tuning_target_recalls.begin(), tuning_target_recalls.end());
            tuned.insert(target_recalls.begin(), target_recalls.end());
            tuning_target_recalls.assign(tuned.begin(), tuned.end());
            // Each search is single threaded: evaluate() and the tuning sweeps run several at once,
            // each on its own thread, and preparation raises this explicitly.
            omp_set_num_threads(1);
        }
        // A method's own setting, from METHOD_SETTINGS in experiments/endor.conf.
        std::string setting(const std::string &name) const
        {
            auto entry = settings.find(name);
            require(entry != settings.end(), "Missing METHOD_SETTINGS[" + name + "] in the experiment config");
            return entry->second;
        }
        // The tuning targets that are not evaluated: prepared, so that they count in the setup cost,
        // but never searched with.
        std::vector<double> tuning_only_targets() const
        {
            std::vector<double> only;
            for (double target : tuning_target_recalls)
                if (std::find(target_recalls.begin(), target_recalls.end(), target) == target_recalls.end())
                    only.push_back(target);
            return only;
        }
        int setting_int(const std::string &name) const { return parse_int(setting(name)); }
        double setting_real(const std::string &name) const { return parse_real(setting(name)); }
        template <class T>
        std::vector<T> setting_list(const std::string &name) const
        {
            return parse_list<T>(setting(name));
        }
        // A fresh workspace per runner invocation. Created lazily so option parsing and
        // index-only programs do not create preparation directories. Old runs are never read.
        const fs::path &run_directory() const
        {
            if (run_directory_.empty())
            {
                fs::path parent = fs::path(work_dir) / dataset;
                fs::create_directories(parent);
                std::string pattern = (parent / "run-XXXXXX").string();
                require(mkdtemp(pattern.data()) != nullptr, "Cannot create run workspace in " + parent.string());
                run_directory_ = pattern;
            }
            return run_directory_;
        }

    private:
        mutable fs::path run_directory_;

    public:
        // The options as JSON: written to each result's metadata, and hashed into its file name
        // so that runs with different settings never overwrite each other.
        std::string json() const
        {
            std::ostringstream out;
            out << "{\"data_dir\":" << json_quote(data_dir) << ",\"dataset\":" << json_quote(dataset) << ",\"metric\":" << json_quote(metric) << ",\"testing_workloads\":[";
            for (size_t i = 0; i < testing_workloads.size(); ++i)
                out << (i ? "," : "") << json_quote(testing_workloads[i]);
            out << "]"
                << ",\"learning_queries\":" << learning_queries << ",\"tuning_queries\":" << tuning_queries << ",\"validation_queries\":" << validation_queries << ",\"testing_queries\":" << testing_queries << ",\"num_experiments\":" << num_experiments << ",\"M\":" << M << ",\"ef_construction\":" << ef_construction << ",\"ef_search\":" << ef_search << ",\"nlist\":" << nlist << ",\"nprobe\":" << nprobe << ",\"build_threads\":" << build_threads << ",\"index_threads\":" << index_threads << ",\"search_threads\":" << search_threads << ",\"index_dir\":" << json_quote(index_dir) << ",\"work_dir\":" << json_quote(work_dir) << ",\"results_dir\":" << json_quote(results_dir) << ",\"k\":[";
            for (size_t i = 0; i < k_values.size(); ++i)
                out << (i ? "," : "") << k_values[i];
            out << "],\"target_recalls\":[";
            for (size_t i = 0; i < target_recalls.size(); ++i)
                out << (i ? "," : "") << target_recalls[i];
            out << "],\"tuning_target_recalls\":[";
            for (size_t i = 0; i < tuning_target_recalls.size(); ++i)
                out << (i ? "," : "") << tuning_target_recalls[i];
            out << "],\"settings\":{";
            bool first = true;
            for (const auto &[name, value] : settings)
            {
                out << (first ? "" : ",") << json_quote(name) << ":" << json_quote(value);
                first = false;
            }
            out << "}}";
            return out.str();
        }
    };

    // Queries of one split and their ground truth: the first eligible rows, or a fixed
    // testing sample (ENDORDataLoader::query_rows). Cross-split overlap filtering may reduce
    // the count. Missing rows or insufficient ground-truth depth stop the run.
    struct ENDORQueries
    {
        std::string name; // ENDORDataLoader's query type, e.g. "testing-default"
        int count, dimension, groundtruth_depth;
        std::vector<int> rows; // each query's row in the split's file: its qid in the results
        std::vector<float> vectors;
        std::vector<int> groundtruth;
        // The hashes of both files and the count, for result provenance.
        std::string identity;
        // `groundtruth_depth` is the largest k, or `min_groundtruth_depth` if a method reads deeper (Auncel's curves).
        ENDORQueries(const ENDOROptions &options, const std::string &split, int requested, int dimension, int min_groundtruth_depth = 0) : name(split.find('-') == std::string::npos ? split + "-default" : split), count(requested), dimension(dimension)
        {
            ENDORDataLoader loader(options.data_dir, options.dataset, options.metric, options.query_overlap);
            rows = loader.query_rows(name, count);
            count = int(rows.size()); // May be smaller after excluding cross-split duplicates.
            auto queries = loader.load_query_vectors(name, rows);
            auto file_groundtruth = loader.load_groundtruth(name, rows);
            require(queries.count == count && file_groundtruth.count == count, "Requested " + to_text(count) + " queries from " + name + ", but only " + to_text(std::min(queries.count, file_groundtruth.count)) + " are available");
            require(queries.dimension == dimension, "Query dimension mismatch in " + name);
            const int max_k = std::max(min_groundtruth_depth, *std::max_element(options.k_values.begin(), options.k_values.end()));
            require(file_groundtruth.dimension >= max_k, "Insufficient ground truth depth");
            for (float value : queries.values)
                require(std::isfinite(value), "Nonfinite query");
            vectors = std::move(queries.values);
            // Keep each query's first max-k true neighbours only: every method and measure reads at
            // most k of them (Auncel's curves at most AUNCEL_MAX_TOPK), and the files' 5,000 would
            // hold 1.6 GB for 80K learning queries.
            groundtruth_depth = max_k;
            groundtruth.resize(size_t(count) * max_k);
            for (int i = 0; i < count; ++i)
                std::copy_n(file_groundtruth.values.data() + size_t(i) * file_groundtruth.dimension, max_k, groundtruth.data() + size_t(i) * max_k);
            identity = file_hash(loader.query_vectors_path(name)) + file_hash(loader.groundtruth_path(name)) + to_text(count);
        }
        const float *query(int i) const { return vectors.data() + size_t(i) * dimension; }
        const int *groundtruth_of(int i) const { return groundtruth.data() + size_t(i) * groundtruth_depth; }
    };
    // The query sets every chosen setting is evaluated on: validation (unless no
    // validation queries are requested), then every available configured testing workload.
    inline std::vector<ENDORQueries> evaluation_queries(const ENDOROptions &options, int dimension)
    {
        std::vector<ENDORQueries> sets;
        if (options.validation_queries > 0)
            sets.emplace_back(options, "validation", options.validation_queries, dimension);
        ENDORDataLoader loader(options.data_dir, options.dataset, options.metric, options.query_overlap);
        size_t testing_sets = 0;
        for (const auto &workload : options.testing_workloads)
        {
            std::string name = "testing-" + workload;
            // Skip only an entirely absent generated workload. Half-written data is an error.
            if (workload != "default" && !fs::exists(loader.query_vectors_path(name)) && !fs::exists(loader.groundtruth_path(name)))
            {
                std::cout << "Skipping " << options.dataset << '/' << name << ": generated workload is absent\n";
                continue;
            }
            sets.emplace_back(options, name, options.testing_queries, dimension);
            ++testing_sets;
        }
        require(testing_sets > 0, "No testing workloads available for " + options.dataset);
        return sets;
    }

    // Run body(i) for every query i from 0 to count - 1, `threads` queries at a time, each on its
    // own thread: the searches of evaluate() and of the tuning sweeps. Query i runs on search
    // thread i % threads (search_thread()), so it must be safe to call from several threads
    // at once; a search that needs scratch space of its own keeps one per search thread. OpenMP
    // must start exactly `threads` threads, so a run never silently searches on fewer. An exception
    // cannot leave an OpenMP parallel region (the program would abort without a message), so the
    // first one is rethrown once every thread has stopped.
    inline int search_thread() { return omp_get_thread_num(); }

    // Return f() run as thread 0 of a one-thread OpenMP team. Some libraries keep per-thread buffers
    // sized for the threads they saw when created and index them by omp_get_thread_num() (LightGBM's
    // single-row predictors do), which inside a search would be the search thread's number. Give
    // each search thread its own such object, choose it with search_thread() outside this call, and
    // run the library call through it.
    template <class F>
    auto as_thread_zero(F f)
    {
        decltype(f()) result{};
        std::exception_ptr failure;
#pragma omp parallel num_threads(1)
        {
            try
            {
                result = f();
            }
            catch (...)
            {
                failure = std::current_exception();
            }
        }
        if (failure)
            std::rethrow_exception(failure);
        return result;
    }

    template <class Body>
    void for_each_query(int count, int threads, Body body)
    {
        int started = 0;
        std::exception_ptr failure;
#pragma omp parallel num_threads(threads)
        {
#pragma omp single
            started = omp_get_num_threads();
            if (started == threads)
            {
#pragma omp for schedule(static, 1)
                for (int i = 0; i < count; ++i)
                {
                    try
                    {
                        body(i);
                    }
                    catch (...)
                    {
#pragma omp critical(endor_query_failure)
                        if (!failure)
                            failure = std::current_exception();
                    }
                }
            }
        }
        require(started == threads, "OpenMP started " + std::to_string(started) + " search threads instead of " + std::to_string(threads) + " (check OMP_THREAD_LIMIT)");
        if (failure)
            std::rethrow_exception(failure);
    }

    // Use `count` OpenMP threads for preparation work within a scope. Searches run
    // outside such scopes, each on one thread.
    struct ENDORPreparationThreads
    {
        explicit ENDORPreparationThreads(int count) { omp_set_num_threads(count); }
        ~ENDORPreparationThreads() { omp_set_num_threads(1); }
    };

    // The process ID of the preparation subprocess running now (run_subprocess: the index
    // builder), or 0. Preparation runs them one at a time, and none starts processes of its own.
    inline std::atomic<pid_t> endor_subprocess{0};

    // A process's anonymous resident memory, in bytes: what it allocated itself (indexes, models,
    // buffers), without file-backed pages such as the memory-mapped base vectors that only scoring
    // reads. /proc/<process>/statm counts resident pages, and among them the shared ones (file-backed
    // and shared memory); the rest are anonymous. 0 if it cannot be read (the process has exited).
    inline uint64_t anonymous_memory_bytes(const std::string &process)
    {
        std::ifstream statm("/proc/" + process + "/statm");
        uint64_t size = 0, resident = 0, shared = 0;
        if (!(statm >> size >> resident >> shared) || resident < shared)
            return 0;
        return (resident - shared) * uint64_t(sysconf(_SC_PAGESIZE));
    }

    // What this process holds now, with its running preparation subprocess, if any.
    inline uint64_t held_memory_bytes()
    {
        uint64_t bytes = anonymous_memory_bytes("self");
        pid_t subprocess = endor_subprocess;
        if (subprocess > 0)
            bytes += anonymous_memory_bytes(std::to_string(subprocess));
        return bytes;
    }

    // The peak of held_memory_bytes() from construction to stop(), the memusage of a search or a
    // preparation step: sampled at both ends, and every 10 ms in between on a thread of its own. It
    // first returns the memory freed so far to the system, so that only what is still held counts.
    class ENDORPeakMemory
    {
        uint64_t peak_; // written by the sampler only, until it stops
        std::atomic<bool> running_{true};
        std::thread sampler_;

    public:
        ENDORPeakMemory()
        {
            malloc_trim(0);
            peak_ = held_memory_bytes();
            sampler_ = std::thread([this]
            {
                while (running_)
                {
                    peak_ = std::max(peak_, held_memory_bytes());
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
            });
        }
        // The peak, in MiB.
        double stop()
        {
            running_ = false;
            sampler_.join();
            peak_ = std::max(peak_, held_memory_bytes());
            return double(peak_) / (1 << 20);
        }
        ~ENDORPeakMemory()
        {
            if (sampler_.joinable())
            {
                running_ = false;
                sampler_.join();
            }
        }
    };

    // One row of a result's _preparation.csv: a step's name and file, what it cost to make,
    // and whether this run reused it. (Every step currently leaves `shared` true.)
    struct ENDORPreparationStep
    {
        // Reused artifacts keep their original cost. Imported indexes may have no
        // recorded build time; time_known distinguishes that from a free build.
        std::string step, artifact;
        double seconds;
        bool reused;
        bool shared = true;
        bool time_known = true;
        double memusage = -1; // the step's peak memory in MiB (ENDORPeakMemory); negative if unknown
    };

    // A shared index as a runner loaded it.
    template <class Pointer>
    struct ENDORLoadedIndex
    {
        Pointer index;
        fs::path path;
        std::string identity;                    // hash of the index file
        std::vector<ENDORPreparationStep> steps; // building (if known) and loading it
    };
    // The metric in a shared index's file name: "ip" (inner product) or "l2".
    inline std::string metric_tag(const std::string &metric) { return metric == "inner-product" ? "ip" : "l2"; }
    // Build a shared index file once: `build` writes it to a temporary file and returns the seconds
    // the index itself took to build (not loading the vectors, nor writing the file). The file is
    // renamed when complete, and those seconds are saved next to it, in <index>.build_seconds, with
    // the peak memory of the build (this process and the index builder) in <index>.build_memusage.
    // Returns whether it already existed. An existing file is reused whatever built it, so delete it
    // after changing how an index is built, unless the changed setting is part of its file name.
    template <class Build>
    bool build_index_once(const fs::path &path, Build build)
    {
        fs::create_directories(path.parent_path());
        if (fs::exists(path))
            return true;
        fs::path temporary = path.string() + ".tmp";
        ENDORPeakMemory memory;
        double build_seconds = build(temporary);
        double build_memusage = memory.stop();
        fs::rename(temporary, path);
        std::ofstream(path.string() + ".build_seconds") << std::setprecision(17) << build_seconds << '\n';
        std::ofstream(path.string() + ".build_memusage") << std::setprecision(17) << build_memusage << '\n';
        return false;
    }
    // The preparation steps of a loaded index: its build (reused if the file existed) and this
    // runner's load and validation, with their peak memory. An index built before build_memusage was
    // recorded has an unknown build memory.
    inline std::vector<ENDORPreparationStep> index_steps(const fs::path &path, bool existed, double load_seconds, double load_memusage)
    {
        double build_seconds = 0, build_memusage = -1;
        std::ifstream saved(path.string() + ".build_seconds");
        bool known = bool(saved >> build_seconds);
        std::ifstream saved_memory(path.string() + ".build_memusage");
        if (!(saved_memory >> build_memusage))
            build_memusage = -1;
        return {{"index_build", path.string(), build_seconds, existed, true, known, build_memusage}, {"index_load_validate", path.string(), load_seconds, false, true, true, load_memusage}};
    }

    // Preparation outputs from this invocation, in its fresh workspace. Stages have
    // readable names (e.g. k100/target0.9). build always executes; build_shared explicitly
    // shares identified dependencies within the current sweep and retains producer costs.
    class ENDORPreparation
    {
        const ENDOROptions &options_;

    public:
        fs::path directory;
        std::vector<ENDORPreparationStep> steps;
        ENDORPreparation(const ENDOROptions &options, const std::string &method, const std::string &stage) : options_(options), directory(options.run_directory() / method / stage) { fs::create_directories(directory); }
        template <class Build>
        fs::path build(const std::string &name, Build produce)
        {
            return build_at(name, directory / name, produce);
        }

    private:
        template <class Build>
        fs::path build_at(const std::string &name, const fs::path &path, Build produce)
        {
            fs::create_directories(path.parent_path());
            fs::path temporary = path.string() + ".tmp";
            fs::remove_all(temporary);
            // The step's peak memory: this process and the index builder, if it runs it.
            ENDORPeakMemory memory;
            auto start = ENDORClock::now();
            produce(temporary);
            double seconds = seconds_since(start);
            double memusage = memory.stop();
            require(fs::exists(temporary), "Preparation did not produce " + temporary.string());
            if (fs::is_directory(path))
                fs::remove_all(path);
            fs::rename(temporary, path);
            steps.push_back({name, path.string(), seconds, false});
            steps.back().memusage = memusage;
            return path;
        }

    public:
        // Explicitly share only deterministic dependencies. The launcher creates a fresh scope
        // for each sweep; direct runner calls share only within their own invocation. Keep the
        // producer's path and original cost, as for a shared index. Nothing is published on failure.
        template <class Build>
        fs::path build_shared(const std::string &name, const std::string &dependencies, Build produce)
        {
            const char *scope = std::getenv("ENDOR_PREPARATION_SCOPE");
            fs::path root = scope && *scope ? fs::path(scope) : options_.run_directory();
            root /= "shared-preparation";
            fs::create_directories(root);
            std::string key = std::string(ENDOR_SOURCE_ID) + "\n" + options_.json() + "\n" + dependencies + "\n" + name;
            uint64_t hash = 14695981039346656037ULL;
            for (unsigned char c : key)
            {
                hash ^= c;
                hash *= 1099511628211ULL;
            }
            fs::path manifest = root / std::to_string(hash);
            if (fs::exists(manifest))
            {
                std::ifstream in(manifest);
                std::string saved_key, artifact;
                double seconds, memusage;
                require(bool(in >> std::quoted(saved_key) >> std::quoted(artifact) >> seconds >> memusage) && saved_key == key && fs::exists(artifact) && std::isfinite(seconds) && seconds >= 0, "Invalid shared preparation manifest " + manifest.string());
                steps.push_back({name, artifact, seconds, true});
                steps.back().memusage = memusage;
                return artifact;
            }
            // Producer and consumer must record the same path even with the default relative WORK_DIR.
            auto artifact = build_at(name, fs::absolute(directory / ("shared-" + std::to_string(hash)) / name).lexically_normal(), produce);
            fs::path temporary = manifest.string() + ".tmp";
            {
                std::ofstream out(temporary);
                out << std::quoted(key) << '\n' << std::quoted(fs::absolute(artifact).string()) << '\n' << std::setprecision(17) << steps.back().seconds << '\n' << steps.back().memusage << '\n';
                out.close();
                require(bool(out), "Cannot publish shared preparation " + temporary.string());
            }
            fs::rename(temporary, manifest);
            return artifact;
        }
    };

    // One query's answer, as a method's search returns it to evaluate() or tune_grid().
    struct ENDORResult
    {
        std::vector<int64_t> ids;             // base-row IDs; -1 is padding and gets skipped
        uint64_t distance_count = 0;          // every distance computed, coarse centroids included
        std::vector<double> per_query_values; // one per ENDORResultInfo::per_query_columns entry
    };
    using ENDORNamedValues = std::vector<std::pair<std::string, double>>;
    // What a result file records besides the per-query measurements.
    struct ENDORResultInfo
    {
        std::string method;
        int k;
        double target_recall;
        std::string index_identity;                    // the searched index or model
        std::vector<ENDORPreparationStep> preparation; // every preparation step, with its cost
        std::vector<std::string> per_query_columns;    // names of ENDORResult::per_query_values
        ENDORNamedValues setting;                      // the chosen setting, written on every row
    };

    // Search every query of one split with one fixed setting and write its result
    // files: one row per query, the returned IDs, the preparation steps, and JSON
    // metadata. Only `search` is timed, so it holds the whole answer to one query and
    // nothing else: the method's search, returning IDs, distance count and per-query
    // values. Scoring and file writing happen after the timer stops. SEARCH_THREADS queries are
    // searched at a time (for_each_query), so `search` must be safe to call from several threads,
    // and each query's latency is measured while the others run.
    template <class Search>
    void evaluate(const ENDOROptions &options, const ENDORResultInfo &info, const ENDORQueries &queries, const ENDORScorer &scorer, Search search)
    {
        // File names hold the index parameters, target, split and query count, for example
        // M32_efC500_nlist1024_target0.9_testing-default_q1000. A rerun of the same setting into the
        // same results folder replaces its files; the JSON metadata records which run wrote them.
        fs::path directory = fs::path(options.results_dir) / info.method / options.dataset / ("k" + to_text(info.k));
        fs::create_directories(directory);
        std::string stem = "M" + to_text(options.M) + "_efC" + to_text(options.ef_construction) + "_nlist" + to_text(options.nlist) + "_target" + to_text(info.target_recall) + "_" + queries.name + "_q" + to_text(queries.count);
        // The four files are written under temporary names and get their final names only once
        // every query is done, so an interrupted run leaves the previous files as they were.
        auto final_path = [&](const std::string &suffix) { return directory / (stem + suffix); };
        auto temporary_path = [&](const std::string &suffix) { return directory / (stem + suffix + ".tmp"); };

        // The preparation steps and what each one cost.
        std::ofstream preparation(temporary_path("_preparation.csv"));
        preparation << "step,k,target,seconds,reused,shared,artifact,memusage\n";
        for (const auto &step : info.preparation)
            preparation << csv_quote(step.step) << ',' << info.k << ',' << info.target_recall << ',' << (step.time_known ? to_text(step.seconds) : "") << ',' << step.reused << ',' << step.shared << ',' << csv_quote(step.artifact) << ',' << (step.memusage >= 0 ? to_text(step.memusage) : "") << '\n';

        // The metadata: what was run, on what, and from which sources.
        struct utsname machine{};
        uname(&machine);
        // The run_endor.sh sweep that ran it (empty for a direct call); its record of the machine,
        // software and wall times is RESULTS_DIR/sweeps/<the scope's name>.txt.
        const char *sweep = std::getenv("ENDOR_PREPARATION_SCOPE");
        std::ofstream metadata(temporary_path(".json"));
        metadata << "{\n  \"method\": " << json_quote(info.method) << ",\n  \"command\": " << json_quote(options.command) << ",\n  \"run_directory\": " << json_quote(options.run_directory().string()) << ",\n  \"sweep\": " << json_quote(sweep ? sweep : "") << ",\n  \"split\": " << json_quote(queries.name) << ",\n  \"queries\": " << queries.count << ",\n  \"index\": " << json_quote(info.index_identity) << ",\n  \"evaluation\": " << json_quote(queries.identity) << ",\n  \"options\": " << options.json() << ",\n  \"machine\": " << json_quote(std::string(machine.nodename) + " " + machine.release + " " + machine.machine) << ",\n  \"source_fingerprint\": " << json_quote(ENDOR_SOURCE_ID) << ",\n  \"target_recall\": " << info.target_recall << ",\n  \"k\": " << info.k << "\n}\n";

        // The per-query rows and the returned IDs.
        std::ofstream results(temporary_path(".csv")), returned_ids(temporary_path("_ids.csv"));
        require(bool(preparation) && bool(metadata) && bool(results) && bool(returned_ids), "Cannot write results in " + directory.string());
        // The columns: the measures, the query set's throughput and peak memory (each the same on
        // every row), the method's own per-query values, then its chosen setting.
        // scripts/tests/validate_endor_results.py reads these files, so update it along with them.
        results << "qid,recall,dists,rde,dr,latency_ms,qps,memusage";
        for (const auto &column : info.per_query_columns)
            results << ',' << column;
        for (const auto &[column, value] : info.setting)
            results << ',' << column;
        results << '\n' << std::setprecision(12);
        returned_ids << "qid,rank,id\n";

        // Repeat complete query passes, each searching SEARCH_THREADS queries at a time. A query's
        // latency is timed on the thread that searches it; only latency is averaged. Retain the
        // first pass's answers and counters, and write one row per query after all passes.
        std::vector<double> latency_ms(queries.count, 0);
        std::vector<ENDORResult> answers(queries.count);
        double pass_seconds = 0; // wall-clock time of all passes
        // The process's peak memory while the passes run (memusage, in MiB): the index, the
        // method's own structures and every search thread's state.
        ENDORPeakMemory memory;
        for (int experiment = 0; experiment < options.num_experiments; ++experiment)
        {
            auto pass_start = ENDORClock::now();
            for_each_query(queries.count, options.search_threads, [&](int i)
            {
                auto start = ENDORClock::now();
                ENDORResult result = search(queries.query(i));
                latency_ms[i] += 1000 * seconds_since(start);
                if (experiment == 0)
                    answers[i] = std::move(result);
            });
            pass_seconds += seconds_since(pass_start);
        }
        const double memusage = memory.stop();
        // Queries per second over the whole query set: every search of every pass, over the
        // passes' wall-clock time.
        const double qps = double(queries.count) * options.num_experiments / pass_seconds;
        double recall_sum = 0;
        for (int i = 0; i < queries.count; ++i)
        {
            const auto &result = answers[i];
            require(result.per_query_values.size() == info.per_query_columns.size(), "Per-query values do not match their columns");
            // The clock has stopped: scoring and writing cost the method nothing.
            ENDORMeasures measures = scorer(queries.query(i), queries.groundtruth_of(i), info.k, result.ids);
            results << queries.rows[i] << ',' << measures.recall << ',' << result.distance_count << ',' << measures.rde << ',' << measures.dr << ',' << latency_ms[i] / options.num_experiments << ',' << qps << ',' << memusage;
            for (double value : result.per_query_values)
                results << ',' << to_text(value);
            for (const auto &[column, value] : info.setting)
                results << ',' << to_text(value);
            results << '\n';
            for (size_t rank = 0; rank < result.ids.size(); ++rank)
                returned_ids << queries.rows[i] << ',' << rank << ',' << result.ids[rank] << '\n';
            recall_sum += measures.recall;
        }
        preparation.close();
        metadata.close();
        results.close();
        returned_ids.close();
        require(!preparation.fail() && !metadata.fail() && !results.fail() && !returned_ids.fail(), "Result write failed");
        // Every query is done: give the files their final names, the per-query rows last.
        for (std::string suffix : {"_preparation.csv", ".json", "_ids.csv", ".csv"})
            fs::rename(temporary_path(suffix), final_path(suffix));
        std::cout << final_path(".csv") << " mean_recall=" << recall_sum / queries.count << " qps=" << qps << std::endl;
    }

    // Run a preparation program (the index builder) and wait for it to succeed.
    // Arguments go directly to exec, without shell parsing.
    inline void run_subprocess(const std::vector<std::string> &arguments)
    {
        std::vector<char *> argv;
        for (const auto &argument : arguments)
            argv.push_back(const_cast<char *>(argument.c_str()));
        argv.push_back(nullptr);
        pid_t child = fork();
        require(child >= 0, "fork failed");
        if (child == 0)
        {
            execvp(argv[0], argv.data());
            // Reached only if the program could not start.
            _exit(127);
        }
        // A running step's memusage includes the subprocess's memory (held_memory_bytes).
        endor_subprocess = child;
        int status;
        bool waited = waitpid(child, &status, 0) == child;
        endor_subprocess = 0;
        require(waited && WIFEXITED(status) && WEXITSTATUS(status) == 0, "Preparation subprocess failed: " + arguments[0]);
    }

    // Run the index builder (src/endor/index_builder/endor_build_index.cpp) with `arguments`, then
    // `threads` and `output`, to write an index to `output`. The builder gets `threads` (INDEX_THREADS)
    // OpenMP and BLAS threads, above the scripts' limits (BUILD_JOBS OpenMP threads, one BLAS thread).
    // Returns the seconds the index itself took to build, which the builder writes to
    // <output>.build_seconds (removed here).
    inline double run_index_builder(std::vector<std::string> arguments, int threads, const fs::path &output)
    {
        std::string count = to_text(threads);
        arguments.insert(arguments.begin(), {"env", "OMP_THREAD_LIMIT=" + count, "OPENBLAS_NUM_THREADS=" + count, "MKL_NUM_THREADS=" + count, "BLIS_NUM_THREADS=" + count, ENDOR_INDEX_BUILDER});
        arguments.push_back(count);
        arguments.push_back(output.string());
        run_subprocess(arguments);
        fs::path seconds_file = output.string() + ".build_seconds";
        double seconds;
        require(bool(std::ifstream(seconds_file) >> seconds), "The index builder saved no build time");
        fs::remove(seconds_file);
        return seconds;
    }
} // namespace endor
