# ENDOR: instructions for coding assistants

This file holds the repository rules for LLM coding assistants: what the benchmark is, where
things are, how to change code, and the known issues to keep in mind when reading results.
[docs/DESIGN.md](docs/DESIGN.md) is the specification: datasets, shared indexes, what a runner
does, tuning, and the measures. [experiments/endor.conf](experiments/endor.conf) holds the
actual defaults. When prose and code disagree, the code is what ran: fix the prose, or record
the discrepancy.

`README.md` is being rewritten. Until it is restored, use this file and `docs/DESIGN.md`.

The known-issue list below was last reviewed on 2026-11-17, against commit `98909ddd`. Its
first version (2026-11-11, commit `0ba52f80`) was a code review.

## What the benchmark is

ENDOR / Endor-DR-Bench benchmarks **declarative-recall approximate nearest-neighbor search on CPU**.
Given a query, k and a requested recall, a method chooses how much search work to do. The benchmark
measures the returned neighbors, distance computations, latency, throughput, memory and preparation
costs. A run that finishes does not mean a method reached its requested recall: that is measured
per query.

There are **20 runner variants**. Most share one IVF index or one of two HNSW graphs (hnswlib's and
Faiss's), so differences come from the stopping rules, models and calibration, not from the index.
LIRA keeps its own learned partitions. This benchmarks the integrated implementations and their
documented adaptations, not every paper's complete system.

Every model is trained inside its runner, in C++: LightGBM through its C API (ANNiE, LAET, DARTH+,
QBAT-IVF) and libtorch, PyTorch's C++ library (PCE-IVFPQ, LIRA). **No runner starts Python**; the
only subprocess is the index builder. Python is used for dataset preparation, tests and analysis.

## Repository map and execution flow

| Location | Responsibility |
|---|---|
| `experiments/endor.conf` | Bash config: datasets, methods, k and target sweeps, threads, learning counts per method (`LEARNING_QUERIES`), method settings (`METHOD_SETTINGS`), paths and `DEPENDENCY_PREFIXES`. |
| `experiments/run_endor.sh`, `runner_options.sh` | Build the selected methods, then run each method and dataset in turn with explicit options; write a sweep record (machine, dependencies, git state) to `results/sweeps/`. |
| `experiments/build_endor.sh` | Build the shared Faiss and the index builder, then each method's own CMake project. There is no root CMake project. Creates the CPU-only torch environment (`build/venvs/torch`) for Quake, LIRA and PCE-IVFPQ. |
| `experiments/install_dependencies.sh` | Install, without root, the libraries and Python packages on a new server. |
| `experiments/slurm/` | The cluster's job scripts, each on one whole node but the downloads: build, download and prepare data, create indexes, run, and the test suite (`test_integration.sbatch`). Index and run jobs set `ENDOR_SKIP_BUILD=1`, so they share one finished build. |
| `src/endor/endor_runner.hpp` | Options, query sets, preparation steps (timed, with peak memory), parallel query loop, timing and result files. |
| `src/endor/endor_dataloader.hpp` | Dataset/metric/file-name table, fvecs/ivecs I/O, overlap filtering, testing samples. |
| `src/endor/endor.hpp` | The measures: ID recall, relative distance error (RDE), distance ratio (DR). |
| `src/endor/endor_tuning.hpp` | Grid evaluation and selection by mean recall and mean distance count. |
| `src/endor/endor_{ivf,hnsw,faiss_hnsw}.hpp` | Load, build and validate the three shared index formats; hnswlib distance counting. |
| `src/endor/endor_adaptive_ivf.hpp` | Incremental IVF scans and lifted distance features (LAET-IVF, Auncel, PCE-IVFPQ, QBAT-IVF). |
| `src/endor/endor_regression.hpp` | LightGBM training and prediction through its C API, reproducing `lgb.train`. |
| `src/endor/endor_numpy.hpp`, `endor_torch.hpp` | Exact ports of numpy's permutations and float32 sums, scikit-learn's StandardScaler, and PyTorch's CPU Adam step, for the trainers that replaced Python scripts. |
| `src/endor/endor_faiss_hnsw_search.hpp` | Faiss's own HNSW search, with PiP's rule and Ada-Ef's two phases as hooks. |
| `src/endor/index_builder/` | Builds every shared index, the same way whichever method needs it first. |
| `src/commons/faiss/` | The shared stock Faiss (1.15). ConANN, Quake, DARTH and PatienceEE compile their own forks. |
| `src/methods/<Method>/endor_*` | Endor's integration: preparation, training, tuning, search, reporting. Everything else in the folder is upstream code. |
| `src/methods/<Method>/README.md` | The method's adaptations, limitations and dependencies. |
| `docs/method_repo_changes/*.upstream.json` | Where each method came from (repository, commit) and which upstream files each port follows. |
| `scripts/` | `dataset_organizer.py` (downloads raw files, writes the splits and ground truth, then calls `query_generator.py` for the generated hardness workloads of GLOVE1M and DEEP10M); `download_raw.py` (only the downloads, ahead of the preparation); `run_benchmark.py` (runs `analysis/benchmark.ipynb` on a fresh reproduction run). |
| `requirements.txt` | The Python packages of the scripts, tests and notebooks, pinned; hephaestus (`query_generator.py`) is installed from GitHub apart, without its declared dependencies (the file says why). |
| `scripts/tests/` | Shared checks, the synthetic integration suite and result rescoring. |
| `analysis/` | `benchmark.ipynb`, which draws the paper's figures and tables and writes the supplement (`scripts/run_benchmark.py` runs it on a fresh run); not a substitute for result metadata. |
| `docs/` | `DESIGN.md`, the supplement (`endor_supplementary.pdf`), GLOVE1M's query rows, the upstream records and `assets/` (the README's images). |
| `build/`, `index/`, `work/`, `results/` | Local build products, cached indexes, preparation workspaces and measurements; they may not match the current source. |

A runner parses `ENDOROptions`, maps and validates the base vectors, loads its index, fits on the
learning queries, selects settings on the tuning queries when it has any, then calls `evaluate()`
on the validation and testing queries.

### Method families

| Variants | Index | Preparation and decision |
|---|---|---|
| Quake | Shared IVF, converted into static Quake partitions (libtorch) | Geometric adaptive partition scanning over the `IVF_NPROBE` nearest lists; no learning or tuning. |
| ConANN | Shared IVF, ConANN's Faiss fork | Learning queries set the regularization; tuning queries calibrate a conformal threshold per target. |
| Ada-Ef | Shared hnswlib HNSW | Base distance statistics and a learned score-to-ef table. Inner-product datasets only, on the raw vectors (its authors confirmed this is fine). |
| ANNiE-simple, ANNiE-quantile | Shared hnswlib HNSW | A LightGBM budget (L1 or quantile loss) predicted after a feature phase. |
| PiP | Shared hnswlib HNSW | Patience and saturation tuned at the efSearch ceiling. |
| REM-HNSW, REM-IVF | Shared Faiss HNSW / IVF | Baselines: one efSearch or nprobe per k and target, by binary search on tuning recall. |
| LIRA | Its own learned redundant partitions | k-means on a base sample, a probing MLP (libtorch), one redundant partition per vector; probability threshold tuned. |
| LAET-HNSW, LAET-IVF | Shared Faiss HNSW / IVF | A LightGBM model of nearest-neighbor work; budget multiplier tuned. |
| Auncel | Shared IVF | Geometric recall curves over 100 candidates (`AUNCEL_MAX_TOPK`); multiplier and margin tuned. |
| PCE-IVFPQ | **Shared IVF-Flat**, despite the name | PCE-Net (libtorch) predicts the list count; scaling factor tuned. No PQ, no HBK-means. |
| QBAT-IVF | Shared IVF | From its paper (no public code): a LightGBM median model predicts each query's list budget from two centroid-distance features; budget factor tuned. |
| DARTH+-HNSW, -IVF; DARTH+LB-HNSW, -IVF | Shared Faiss HNSW / IVF, DARTH's fork | A LightGBM model predicts recall from search traces at adaptive intervals; LB adds a lower-quantile model. No tuning split. |
| PatienceEE-IVF | Shared IVF, PatienceEE's Faiss fork | The rule-only patience and tolerance exit, tuned. |
| SPANN-IVF | Shared IVF | A port of SPANN's centroid-distance pruning rule; epsilon tuned. SPANN's own index is not used. |

Four Faiss-graph variants (PiP-faiss, Ada-Ef-faiss, ANNiE-simple-faiss, ANNiE-quantile-faiss) port
the hnswlib methods onto the shared Faiss HNSW graph; they are not in the default `METHODS`.
Each has its own folder (`src/methods/PiP-faiss/`, `Ada-Ef-faiss/`, `ANNiE-faiss/`) and reuses
its original method's code without changing it. Run them with
`bash experiments/run_endor.sh experiments/endor.conf PiP-faiss Ada-Ef-faiss ANNiE-simple-faiss ANNiE-quantile-faiss`.
PiP-faiss with patience disabled is exactly REM-HNSW's search.

## Data, measurements and defaults

- **Datasets.** L2: DEEP10M/50M/100M, GIST1M, UCASELAW7M. Inner product: GLOVE1M, T2I10M/50M/100M,
  MSMARCO8M. Raw inner product (MIPS) is intentional: nothing is normalized. MSMARCO8M, DEEP and
  UCASELAW7M happen to be unit norm; GLOVE1M, T2I's base and GIST1M are not.
- **Preparing them.** `dataset_organizer.py` writes `DATA_DIR/<DATASET>/`: the base,
  `learn.80K.fvecs`, `tuning.1K.fvecs`, `validation.1K.fvecs`, `query.<size>.fvecs`, and ground
  truth of 5,000 neighbors per query (Faiss flat search). It downloads any raw file missing from
  its `RAW_DIR`: only the rows used of DEEP's and T2I's 1B-vector files, GIST1M's archive,
  UCASELAW7M's files, MSMARCO8M's Hugging Face files, and GLOVE1M from Stanford's GloVe files (the
  base rebuilt as ann-benchmarks builds `glove-100-angular.hdf5`, the earlier queries from their
  rows in `docs/glove1m_query_rows.txt`). A run is meant to prepare its data and run every method on one
  server: vectors are identical anywhere, but the seed-42 splits and the ground truth can differ
  slightly across numpy, BLAS or Faiss versions.
- **Splits.** Learning takes the first rows a method asks for (`LEARNING_QUERIES`: 0 to 80K).
  Other splits drop exact duplicates of earlier splits at read time; tuning and validation take the
  first eligible rows; testing takes a fixed SplitMix64-ranked sample, searched in file order. The
  saved `qid` is the file row. Generated testing workloads (easy to veryhard by default) test distribution
  shift.
- **Measures.** Recall: the first k true IDs among the first k distinct returned IDs (`-1` is
  padding). RDE and DR recompute distances from the base vectors outside the search timer (on inner
  product through the lift `sqrt(|q|^2 + M^2 - 2 q.x)`); a zero distance counts as 1e-10, so RDE
  stays finite; a missing result counts as the farthest possible distance.
- **Work.** `dists` counts query-to-vector and query-to-centroid distances, repeats included; not
  model inference, heap updates or other arithmetic.
- **Threads.** `SEARCH_THREADS` (128) single-threaded searches run at once, so latency is measured
  under that load. `INDEX_THREADS` builds the shared indexes; `BUILD_JOBS` bounds compilation and
  preparation.
- **Memory placement.** Every runner and index build runs under `NUMA_POLICY`
  (`numactl --interleave=all`), which spreads its memory over the 8 NUMA nodes. The cluster runs
  before 2026-12-27 had no policy: an index read by one thread sat on whichever nodes that thread
  ran on, and since 128 IVF scans are limited by memory bandwidth, some processes searched up to
  2x slower than others on the same node and data. Their timings are not comparable across jobs;
  the notebook estimates the 50M/100M ones (`SCALE_ESTIMATES_ON`).
- **Timing.** `evaluate()` times the whole search callback, feature extraction and inference
  included. QPS is the query count over a pass's wall time, not `1000 / mean latency`.
- **Preparation.** Fresh in every invocation, except artifacts shared within one sweep; shared
  indexes persist. Each `_preparation.csv` row has its `seconds` and peak `memusage`; reused steps
  keep their producer's cost, so summing every CSV double-counts.
- **Results.** `RESULTS_DIR/<Method>/<DATASET>/k<k>/`: `.csv`, `_ids.csv`, `_preparation.csv` and
  `.json` per setting and query set. Keep all four and the preparation workspace.
- **Defaults.** GLOVE1M, T2I10M, DEEP10M, GIST1M, T2I50M, T2I100M; all 20 variants; k = 10, 100,
  250; targets 0.70 to 0.95 in steps of 0.05, and 0.99, evaluated; tuning targets 0.05 to 0.95 in
  steps of 0.05, and 0.99, prepared by every method with a per-target setting (REM, PiP, PiP-faiss,
  LAET, LIRA, PCE-IVFPQ, PatienceEE, SPANN, QBAT, Auncel, ConANN; DESIGN "Tuning"); HNSW M=64, efConstruction=500, efSearch
  ceiling 5000; IVF nlist = nprobe = 2048; 128 threads everywhere (a cluster node's cores). Paths and
  `DEPENDENCY_PREFIXES` are machine-specific.

Commands, from the repository root:

```bash
bash experiments/install_dependencies.sh ~/endor-deps        # a new server, without root
python3 scripts/dataset_organizer.py DEEP10M
bash experiments/build_endor.sh experiments/endor.conf REM-HNSW REM-IVF
bash experiments/run_endor.sh experiments/endor.conf REM-HNSW REM-IVF
bash experiments/create_all_indexes.sh experiments/endor.conf DEEP10M
python3 scripts/tests/validate_endor_results.py DATA_DIR RESULTS_DIR --summary SUMMARY.csv
bash scripts/tests/run_endor_integration.sh                   # the full suite: 20-30 minutes
```

## Conventions for changing code

- **Upstream code stays as published.** Change only Endor's code: `src/endor/`, the `endor_*`
  files of each method, the CMake files and `scripts/tests/`. A necessary change to upstream code goes in
  DESIGN's "Local changes to upstream code" and the method's README.
- **C++ style.** Names from `src/endor/` are written `endor::X`, never `using namespace endor`. One
  statement per line, however long: no wrapped signatures, calls, conditions, strings or loop
  headers; lambda bodies keep their own lines. `.clang-format` (the editor's style with a column
  limit no line reaches) keeps it so. Ground truth is called `groundtruth` everywhere. Upstream
  method code keeps its own style.
- **Scripts stay simple.** Follow [Writing scripts](#writing-scripts).
- **Ported trainers are proven, not assumed.** The C++ trainers that replaced Python scripts (ANNiE,
  LAET, PCE-IVFPQ, LIRA) were checked to write byte-identical model files to the original scripts
  on the same inputs (the scripts are in the git history). Keep that standard when changing them.
  Two details make it work: `endor_numpy.hpp` is compiled without fused multiply-adds (the runners'
  `-march=native` GNU mode would otherwise fuse them), and the libtorch runners link libtorch before
  Faiss, so that libtorch's matrix products keep its own BLAS (MKL).
- **Tests.** Run `scripts/tests/run_endor_integration.sh` after changing shared code, on the cluster
  through `sbatch experiments/slurm/test_integration.sbatch`; compare results with the previous run. ANNiE's and PiP's DEEP10M results always differ between runs, since the
  multi-threaded hnswlib build of the test index is not deterministic; everything else is
  reproducible.
- **Sweeps.** While `run_endor.sh` is running, do not rebuild `build/` (later methods use those
  binaries): build and test in another `BUILD_DIR`, at idle priority. On the cluster, build
  once, then run the index and run jobs with `ENDOR_SKIP_BUILD=1` (`experiments/slurm/`).
  Jobs running at once must not run the same method on the same dataset, nor create the same
  dataset's indexes. Do not rebuild while jobs run.
- **The login node.** Never run heavy multithreaded work on the cluster's login node: only
  compilation pipelines (`experiments/build_endor.sh`), editing, git, LaTeX and job submission.
  Experiments, data preparation, validators, notebook runs over the results, other numerical
  scripts and tests go through sbatch, on a compute node. On a compute node, one check of the
  suite fails: the compute nodes' root file system is diskless, and `/proc/<pid>/statm` reads no
  anonymous memory for its tiny test processes (Linux before 6.2 adds each thread's page counts
  to the process's only every 64 page faults), so their `memusage` is 0 and the result check
  stops the suite at step 3. A benchmark run's `memusage` is off by at most about 64 pages per
  thread, under 32 MB with 128 threads.
- **Commits.** Plain messages, without AI co-author trailers. Commit only when asked.

## Writing scripts

Every script and bash file in this repository is written to be as simple as possible, so that
any collaborator can read it top to bottom and change it with confidence. This applies to code
written by people and by LLM coding assistants alike. Simple beats short, clever, or general:

- **Straight-line steps.** Commands run in order, top to bottom, with a short comment on what
  each step does. Prefer plain `if` statements and `for` loops; avoid nested functions,
  complex parameter expansions, long pipelines and one-liners that need decoding.
- **Settings in one visible place.** Settings come from `experiments/endor.conf` or from plain
  variables at the top of the script, never from defaults buried further down.
- **Repetition over abstraction.** Writing the same three lines twice is better than a helper
  that hides what runs. A plain table (one `case` line per method) is fine; it keeps every
  method's entry in one place.
- **No method logic in scripts.** Searching, tuning and measuring belong in the runners and
  the methods' code; a script only builds programs and calls them.

`experiments/build_endor.sh` and `experiments/run_endor.sh` follow these rules: each is one
method table and a loop.

## Adding a method

1. **Code.** Put the method in `src/methods/<Method>/`: the upstream code without git metadata,
   GPU code, its own tests, or files that no build compiles and no runner runs (docs, examples,
   experiment scripts), plus its licence. Record its repository and commit in
   `docs/method_repo_changes/<Method>.upstream.json`. List every local change
   in [DESIGN.md](docs/DESIGN.md#local-changes-to-upstream-code).
2. **Runner.** Write `src/methods/<Method>/endor_<method>_runner.cpp`. Start from a runner on
   the same kind of index: PiP for the hnswlib HNSW, REM for faiss HNSW or IVF, Auncel for a
   tuned faiss IVF method. Every runner goes through the same three phases, and its method's
   functions are named after them: `fit_*` fits on the learning queries (models, curves, tables),
   `tune_*` chooses a setting per recall target on the tuning queries, and `evaluate()` searches
   the validation and testing queries with that setting. A method may skip a phase (PiP and REM
   fit nothing; Ada-Ef, ANNiE and DARTH+ tune nothing). The shared code in `src/endor/` does
   everything except the method's own fitting, tuning and search:
   - `ENDOROptions` parses the common options, and `ENDORDataLoader` maps the base vectors;
   - `load_hnswlib_index()` (`endor_hnsw.hpp`), `load_faiss_hnsw_index()`
     (`endor_faiss_hnsw.hpp`) and `load_ivf_index()` (`endor_ivf.hpp`) load a shared index, or
     have it built once (by the index builder), and return it with its file hash
     and preparation steps;
   - `ENDORQueries` loads the learning and tuning splits, and `evaluation_queries()` the validation
     and testing splits;
   - `ENDORPreparation` executes each preparation step and records its output and cost in the fresh workspace;
   - `tune_grid()` and `select_trial()` (`endor_tuning.hpp`) pick a setting per recall target
     on the tuning split, for methods without a native recall target;
   - `evaluate()` repeats complete query passes `NUM_EXPERIMENTS` times, timing only the search callback,
     scores the returned `ENDORResult` and writes the result files; `ENDORResultInfo` names the method,
     k, target, preparation steps, per-query columns and chosen setting they record. It also records
     the process's peak memory (`memusage`), so release what only preparation needs before calling
     it: load the learning queries inside each k's fitting block, and free traces, tables and
     training rows once every target of that k is fitted and tuned.

   [What a runner does](docs/DESIGN.md#what-a-runner-does) and [Rules](docs/DESIGN.md#rules) give the
   contract. Write it in the C++ style above.
3. **Build.** In `src/methods/<Method>/CMakeLists.txt`, include
   `../../endor/endor_build.cmake` and declare the runner with
   `endor_executable(endor_<method>_runner endor_<method>_runner.cpp)`. To link the shared faiss,
   copy REM's `ENDOR_ADDITIONAL_SOURCE_ROOTS` line (it must come before the include) and its two
   `find_package` lines.
4. **Scripts.** Add one line to the method table in `experiments/build_endor.sh` (source folder
   and targets) and in `experiments/run_endor.sh` (runner path). In `experiments/endor.conf`, add
   the method to `METHODS` and `LEARNING_QUERIES`, and its own settings to `METHOD_SETTINGS`
   (the runner reads them with `setting_int()`, `setting_real()` and `setting_list()`). If it
   links the shared Faiss, also add its folder to the shared-Faiss `if` in `build_endor.sh`.
5. **Tests.** Add the method to `RUNNERS` in `scripts/tests/test_sequential_launchers.py`, and to
   `FAISS_USERS` there if it links the shared Faiss. Check that the method runs in the shared
   integration suite and with the quick-test's small dataset and query counts.
6. **Docs.** Add the method to [Compared methods](docs/DESIGN.md#compared-methods) and
   [Queries per method](docs/DESIGN.md#queries-per-method), and write its README: where it comes
   from, how the Endor runner adapts it, and how to run it. When `README.md` is restored, add
   the method there too.

## Known issues from the 2026-11-11 review

The first version of this guide listed eight findings. Their status now:

1. **Search ceilings mean different things.** Partly fixed. Quake now takes its candidates from
   `IVF_NPROBE`, and LAET-HNSW is bounded by efSearch, with `LAET_MAX_DISTS` (1,000,000) only as a
   guard. **Still open:** ANNiE's traversal ignores efSearch, and its predicted budget is not
   clamped (up to `INT_MAX`). The tight-ceiling run of the suite covers ten variants, not all.
2. **PatienceEE's stability rule.** Fixed: neither the first list nor a list after which the top-k
   is still incomplete counts as stable, so an early exit always returns k results.
3. **ANNiE's inner-product lift changes float32 comparisons.** Open. The lifted distance is also
   the graph's search distance, in float32, so distinct raw scores can tie under a large norm
   offset, which can change traversal relative to Ada-Ef and PiP on the same graph. Its effect on
   real data has not been measured.
4. **Tuning objectives and training budgets differ.** By design. Grid tuning picks the cheapest
   mean distance count reaching the mean tuning recall, not the lowest latency or per-query
   coverage; Quake, ANNiE, Ada-Ef and DARTH+ do not tune on that grid. Learning counts range from 0
   to 80K (Ada-Ef 200, ConANN 1K, Auncel 5K, QBAT-IVF 8K, DARTH+ 10K, ANNiE, LAET, LIRA and
   PCE-IVFPQ 80K; DESIGN "Queries per method" gives each one's reason), not an equal budget.
   REM-HNSW's binary search assumes recall increases with efSearch.
5. **Latency includes implementation overhead and cache history.** By design. Callbacks do
   different wrapper work (REM allocates its buffers per query, Quake converts tensors), there is
   no explicit warmup, and concurrent queries share caches and memory bandwidth.
6. **Reproducibility records are incomplete.** Partly fixed. Each sweep's record in
   `results/sweeps/` lists the CPU (`lscpu`), memory, compiler, dependency prefixes, the torch
   environment's packages, the git commit and status, the data and index files, and the memory
   policy (`numactl --show`, `numactl --hardware`, `kernel.numa_balancing`). Still open:
   most results do not hash their learning and tuning files or fitted models (LIRA's identity does
   hash its model files), and shared index names omit their build seed and threads.
7. **Generated workloads.** Open. `relative_contrast()` in hephaestus (upstream code, installed with pip) uses `idxs[k]`, the
   (k+1)-th neighbor, and the generator keeps a query whose relative contrast missed its band after
   too many attempts. A workload named "hard" is not proof that every query is in its band.
8. **Distance-quality conventions.** RDE's zero-distance case is fixed (see Measures). ID recall
   stays strict at tied boundaries: an equally near but different ID counts as a miss.

## Adaptations and method behaviour to keep in mind when reading results

These follow from the methods' own rules and are kept as they are:

- **ANNiE has no online search ceiling.** Its second phase runs until the predicted number of
  distance computations is spent, or until it has visited every node it can reach;
  `HNSW_EF_SEARCH` does not bound it. The predicted budget is the method's decision.
- **ConANN can return no results.** When the score after the first probed list already exceeds
  the calibrated threshold, ConANN's rule returns the results of the lists before it, and
  before the first list there are none. Such a query is charged every centroid and the first
  list, and scores recall 0. In the November 2026 results this happened on DEEP10M, for up to
  63 of 1,000 queries per result file.
- **LIRA can return no results.** A query with no partition whose probability exceeds the
  threshold scans no partition (`lists_scanned` 0) and returns nothing, as upstream does (see
  its [README](src/methods/LIRA/README.md)).
- **LIRA is not bounded by `IVF_NPROBE`.** It probes every partition whose probability exceeds
  the threshold, up to all `IVF_NLIST` of its own partitions. With the default
  `IVF_NPROBE = IVF_NLIST` that is the same list ceiling as the other IVF methods, but each base
  vector sits in two of LIRA's partitions (its nearest and one redundant one), so a full probe
  computes about twice the base vectors' distances. They are all counted in `dists`.
- LIRA has its own redundant index, so equal nlist does not mean equal memory or preparation cost;
  its k-means runs on the shared Faiss 1.15, which on large samples can place a few points
  differently from the faiss-cpu 1.9.0 its script used.
- PCE-IVFPQ runs on IVF-Flat; SPANN-IVF is a pruning-rule port; PatienceEE-IVF uses its rule mode
  only; Quake has static shared partitions; QBAT-IVF is implemented from its paper (QBAT (ML) in
  consistency mode, with an Endor-tuned budget factor).
- Ada-Ef skips the L2 datasets and writes nothing there. Missing variants must not count as zeros
  in aggregates.
- Every method's local changes and deviations are in DESIGN and its README; label results as these
  integrated variants, not as the upstream systems.

How short answers are scored: an answer with fewer than k distinct results (empty, short, or
with duplicates) loses recall for each missing result. For RDE and DR, each missing result
counts as a neighbour at `|q| + M`, the farthest any base vector can be from the query (`M`
the largest base norm). So every query has a finite RDE and stays in the means, and returning
any vector instead of nothing never scores worse. Results scored before November 11, 2026 have
`rde = inf` and `dr = 0` for these answers instead, and the validator rejects them; rerun them.
See [the measures](docs/DESIGN.md#query-file) for the exact definitions.
