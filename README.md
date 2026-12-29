<p align="center">
  <img src="docs/assets/endor_logo.png" alt="ENDOR logo" width="220">
</p>

<h1 align="center">ENDOR: The Battle of Declarative Recall in Vector Search</h1>

<p align="center">
  <a href="https://mchatzakis.github.io/">Manos Chatzakis</a><sup><a href="https://orcid.org/0000-0002-9616-6210"><img src="docs/assets/orcid.svg" alt="ORCID iD" width="14"></a></sup>,
  <a href="https://chaozhang-cs.github.io/">Chao Zhang</a><sup><a href="https://orcid.org/0000-0003-4972-9380"><img src="docs/assets/orcid.svg" alt="ORCID iD" width="14"></a></sup>,
  <a href="https://rjmillerlab.github.io/">Renée J. Miller</a><sup><a href="https://orcid.org/0000-0002-1484-4787"><img src="docs/assets/orcid.svg" alt="ORCID iD" width="14"></a></sup>,
  <a href="https://helios2.mi.parisdescartes.fr/~themisp/">Themis Palpanas</a><sup><a href="https://orcid.org/0000-0002-8031-0265"><img src="docs/assets/orcid.svg" alt="ORCID iD" width="14"></a></sup>
</p>

<p align="center">
  <a href="#">Paper</a> · <a href="docs/endor_supplementary.pdf">Supplementary Material</a>
</p>


<p align="center">
  <img src="docs/assets/endor_overview.png" alt="ENDOR benchmark overview" width="100%">
</p>

Approximate Nearest Neighbor Search (ANNS) trades result quality for search time through static hyperparameters, such as efSearch for k-NN graphs and nProbe for inverted files (IVF), tuned to meet a recall target on average: hard queries fall below the target, while easy ones waste search effort.
Early termination-based declarative recall methods instead adaptively terminate individual queries to meet a user-declared recall target.
Existing methods have been evaluated in isolation, using different datasets, workloads, baselines, and aggregate measures that hide per-query behavior.
We present ENDOR, the first systematic benchmark of early termination-based declarative recall methods for ANNS, integrating state-of-the-art approaches for IVF and $k$-NN graphs and evaluating them beyond average recall.
We examine datasets of varying sizes, dimensionalities, and distance measures, across different values of $k$, recall targets, and workloads.
Our results reveal clear trade-offs: hardness-aware budget estimation and direct recall prediction achieve the best result quality, but typically sacrifice speed and may require longer preparation.
Patience-based methods achieve high throughput and low memory overheads, but lower result quality and require extensive tuning.
Geometry-based methods may require little to no preparation, but their performance varies significantly across datasets, distance measures, and workloads.
We distill guidelines for method selection based on deployment requirements, considering per-query quality, throughput, and preparation costs.


## Reference

To cite ENDOR, please use:

```
Chatzakis, M., Zhang, C., Miller, R. J., & Palpanas, T. (2026). ENDOR: The Battle of Declarative Recall in Vector Search. Preprint.
```

```bibtex
@article{chatzakis2026endor,
  title   = {ENDOR: The Battle of Declarative Recall in Vector Search},
  author  = {Chatzakis, Manos and Zhang, Chao and Miller, Ren{\'e}e J. and Palpanas, Themis},
  journal = {Preprint},
  year    = {2026}
}
```

## Reproducibility

`experiments/reproduce_paper.sh` runs the whole benchmark from scratch on one Linux x86-64 machine or Slurm compute node. 
It installs the dependencies, builds the runners, downloads and prepares the ten datasets (query splits, ground truth and the GLOVE1M and DEEP10M workloads), runs the declarative recall methods, and then runs the analysis notebook to draw the figures and tables.

```bash
ENDOR_THREADS=128 bash experiments/reproduce_paper.sh /path/to/endor-storage
```

**Requirements.** Internet access throughout, GCC 11 or later with OpenMP, make, perl, git, wget, tar and numactl, and terabytes of disk space for the data, ground truth, indexes and workspaces. Memory: the paper's runs peaked at 231 GiB on T2I100M and 167 GiB on DEEP100M, so the machine needs at least 256 GB, and 512 GB leaves headroom. Time: on the paper's 128-core nodes, the runners took about 18 days in all (4.5 of them on T2I100M and 3.1 on T2I50M) and the shared indexes about 2 more, before the downloads and ground truth, so plan for about three weeks. Run it on a dedicated machine or a compute node, never on a cluster login node. Some dataset providers set terms of use; check them before downloading.

**Threads and timings.** `ENDOR_THREADS` defaults to the cores the process can see; the paper used 128 concurrent searches. Another machine or thread count gives other latencies and throughputs.

**Outputs.** Each invocation creates a new `run-XXXXXXXX` folder in the storage directory, with its configuration, commit, git status and diff, Python packages, logs, indexes, workspaces and results (`results/`), and the analysis: figures in `analysis/figures/`, tables in `analysis/benchlogs/`, printed summaries in `analysis.log`, and the supplement's PDF if `pdflatex` is available. Dependencies and prepared datasets are shared under the storage directory, so a stopped run can be started again (in a new run folder, with new indexes and a new sweep). Never run two invocations on the same storage directory at once. The analysis turns off the notebook's corrections for the paper's older results (Ada-Ef's setup memory, ANNiE's setup over all targets and the estimated 50M and 100M timings), which fresh results do not need. Quake's reported setup still leaves out copying the shared IVF into its partitions.


### Slurm

You can submit the whole benchmark to Slurm, specifying your cluster's partition, memory and time limit as needed:

```bash
sbatch --partition=YOUR_PARTITION --cpus-per-task=128 --mem=0 --exclusive --time=21-00:00:00 \
  experiments/slurm/reproduce_paper.sbatch /path/to/endor-storage
```

### Quick-test
We provide a (very) quick test to make sure everything builds and runs without problems on a new machine, with a small sample of GloVe vectors.

```bash
ENDOR_THREADS=4 bash experiments/quick-test.sh /path/to/quick-test-storage
```

Or submit it to Slurm, specifying your cluster's partition, memory and time limit as needed:

```bash
sbatch --cpus-per-task=4 experiments/slurm/quick-test.sbatch /path/to/quick-test-storage
```

The quick-test installs dependencies, builds the declarative recall methods, prepares 10K GloVe vectors and small disjoint query sets, runs the methods and checks if they have valid results. It checks that everything runs, not benchmark quality or speed.

### Docker

You can also install ENDOR with Docker. The provided image is built on an x86 Linux machine, and comes with the quick-test GLOVE subset. You can easily download and run the benchmark with the rest of the datasets.

```bash
docker build --platform linux/amd64 --build-arg ENDOR_SOURCE_COMMIT="$(git rev-parse HEAD)" -t endor:local .
ENDOR_STORAGE="$HOME/endor-container"
mkdir -p "$ENDOR_STORAGE"
docker run --rm --user "$(id -u):$(id -g)" -e ENDOR_THREADS=4 \
  -v "$ENDOR_STORAGE:/work" endor:local
```

The image's default command runs the quick-test; the mounted folder keeps its data, build and results. To run the full benchmark in the container instead:

```bash
docker run --rm --user "$(id -u):$(id -g)" -e ENDOR_THREADS=128 --cap-add SYS_NICE \
  -v "$ENDOR_STORAGE:/work" endor:local bash experiments/reproduce_paper.sh /work
```

`--cap-add SYS_NICE` lets numactl set its memory policy, which Docker's default security profile otherwise refuses.

## Clone and dependencies

You can clone ENDOR with git.

```bash
git clone https://github.com/MChatzakis/ENDOR.git
cd ENDOR
```

Installation requires a C++ compiler with OpenMP (GCC 11 or later), make, perl, git, wget, tar and numactl. 
We make a best-effort attempt to provide an automated installation guide, to locally install all dependencies in a single folder without sudo access.


```bash
bash experiments/install_dependencies.sh ~/endor-deps
```

After running the installer, please configure ENDOR as following:

1. Put the installed Python and CMake first on `PATH`, for example `export PATH="$HOME/endor-deps/python/bin:$PATH"`.
2. In `experiments/endor.conf`, set `DEPENDENCY_PREFIXES` to that folder, and set `DATA_DIR`, `BUILD_JOBS`, `INDEX_THREADS` and `SEARCH_THREADS` for this machine.
3. Set `ENDOR_RAW_DIR`, `ENDOR_DATA_DIR` and `ENDOR_HF_DIR` to the desired data paths, and
   set `ENDOR_DATA_THREADS` for dataset preparation. `ENDOR_DATA_DIR` must match `DATA_DIR`.

For the python based functionalities, a Python 3.12 environment is enough:

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps "hephaestus @ git+https://github.com/Cecca/hephaestus@e860de8b8ab7ad25b0d2862d1282a2b2d1ebd62d"
```

## Download the datasets and prepare workloads
You can easily download all workloads used in ENDOR using  `scripts/dataset_organizer.py`. You can easily modify this script to add new datasets and change its internal settings. Important variables are `ENDOR_RAW_DIR`, `ENDOR_DATA_DIR` and `ENDOR_HF_DIR`. 

```bash
# Optional: download only, without preparing. Name the largest dataset of a family (DEEP100M, T2I100M); its rows include the smaller ones.
python scripts/download_raw.py DEEP100M T2I100M GIST1M GLOVE1M UCASELAW7M MSMARCO8M

# Download anything still missing, write the splits and ground truth, and generate workloads.
python scripts/dataset_organizer.py

# Or selected datasets:
python scripts/dataset_organizer.py GLOVE1M DEEP10M
```

The ten datasets are [GLOVE1M](https://nlp.stanford.edu/projects/glove/), [T2I10M](https://research.yandex.com/blog/benchmarks-for-billion-scale-similarity-search), [T2I50M](https://research.yandex.com/blog/benchmarks-for-billion-scale-similarity-search), [T2I100M](https://research.yandex.com/blog/benchmarks-for-billion-scale-similarity-search) and [MSMARCO8M](https://huggingface.co/datasets/CohereLabs/beir-embed-english-v3) (inner product), and [DEEP10M](https://research.yandex.com/blog/benchmarks-for-billion-scale-similarity-search), [DEEP50M](https://research.yandex.com/blog/benchmarks-for-billion-scale-similarity-search), [DEEP100M](https://research.yandex.com/blog/benchmarks-for-billion-scale-similarity-search), [GIST1M](http://corpus-texmex.irisa.fr/) and [UCASELAW7M](https://comp21storage.z5.web.core.windows.net/caselaw/caselaw_base_embeddings.bin) (L2). Each prepared folder holds the base, an 80K learning pool, 1K tuning queries, 1K validation queries, the official testing queries, and ground truth of 5,000 neighbours. Generated testing workloads (`easy`, `medium`, `hard`, `veryhard`) are written for GLOVE1M and DEEP10M only. Files already present are kept, so a stopped run can be started again.

The generated GLOVE1M and DEEP10M queries and their ground truth are also available under
[`data/workloads/`](data/workloads/README.md), with checksums and instructions for using them.
They require the corresponding prepared base datasets, which are not included.

Point `DATA_DIR` in `experiments/endor.conf` at the prepared datasets before running.

## Compile and run the benchmark

Every run setting is configured in `experiments/endor.conf`. 
Edit it in a copy or directly to change datasets, methods, query counts, k, recall targets, threads or paths.

`experiments/run_endor.sh` builds the selected methods and then runs them one at a time, each on every dataset in `DATASETS`.

```bash
bash experiments/run_endor.sh

bash experiments/run_endor.sh experiments/endor.conf DARTH+ DARTH+LB
bash experiments/run_endor.sh experiments/endor.conf PiP

# To use a custom config:
bash experiments/run_endor.sh my_run.conf
```

To change one run without editing the default file, write a small config:

```bash
source experiments/endor.conf
DATASETS="GLOVE1M"
METHODS="DARTH+ PiP"
K_VALUES="100"
```

```bash
bash experiments/run_endor.sh my_run.conf
```

### Changing learning-query counts
By default, each method uses its fixed `LEARNING_QUERIES` count from `experiments/endor.conf`.
To try different counts, create a config that sources the defaults and overrides the desired
methods, for example:

```bash
# custom-learning.conf
source experiments/endor.conf
DATASETS="GLOVE1M"
METHODS="LAET-IVF QBAT-IVF"
LEARNING_QUERIES[LAET-IVF]=20000
LEARNING_QUERIES[QBAT-IVF]=5000
RESULTS_DIR=results-custom-learning
```

```bash
bash experiments/run_endor.sh custom-learning.conf
```

The count applies to every dataset, k and target in that run; methods use the first N queries
from the learning pool, which holds at most 80K. Methods that do not learn ignore this count.
Use a different `RESULTS_DIR` for each count to avoid overwriting results: result filenames do
not include the learning count. Changing these counts has **not been formally tested for all
methods and datasets**.

Compile only:

```bash
bash experiments/build_endor.sh experiments/endor.conf
bash experiments/build_endor.sh experiments/endor.conf DARTH+ DARTH+LB PiP LIRA LAET-IVF LAET-HNSW
```

Each runner builds the shared indexes it needs the first time. To build them all first:

```bash
bash experiments/create_all_indexes.sh
bash experiments/create_all_indexes.sh experiments/endor.conf T2I50M T2I100M
```

Ada-Ef runs on the inner-product datasets only and skips the L2 ones. Results go to `RESULTS_DIR` (`results/` by default). To rescore saved IDs independently:

```bash
python scripts/tests/validate_endor_results.py DATA_DIR RESULTS_DIR --summary results/summary.csv
```

The integration suite builds every runner and checks it on small synthetic datasets:

```bash
bash scripts/tests/run_endor_integration.sh
```

## Repository layout

```text
experiments/     endor.conf, build/run/index scripts, dependency installer, Slurm jobs
scripts/         dataset download, split preparation, generated workloads and the notebook runner
scripts/tests/   shared checks, integration suite and result validator
src/endor/       shared runner code, measures, index loaders and the index builder
src/methods/     one folder per method: upstream code plus the Endor runner
src/commons/faiss/   shared Faiss used by REM, LAET, Auncel, LIRA, PCE-IVFPQ, QBAT and SPANN-IVF
analysis/        benchmark notebook and paper figures
docs/            DESIGN.md, supplement, upstream records and README images
build/ index/ work/ results/   generated files, ignored by git
```

More details about the internal layout are provided in `docs/DESIGN.md`, while we log changes and updates performed in each method to include it in ENDOR in `docs/method_repo_changes/`. The benchmark runner is in `src/endor/`, and each method has its own runner in `src/methods/<Method>/`.

| Method | One-line description | Upstream |
|---|---|---|
| Quake | Estimates recall from the query ball and stops adaptive IVF scanning at the target. | [repo](https://github.com/marius-team/quake), [paper](https://arxiv.org/abs/2506.03437) |
| ConANN | Stops IVF probing when a conformal threshold on the false-negative rate is crossed. | [repo](https://github.com/soniahorchidan/conann), [paper](https://doi.org/10.14778/3772181.3772184) |
| Ada-Ef | Scores the query from its first distances and looks up `ef` in a score-to-recall table. | [repo](https://github.com/chaozhang-cs/hnsw-ada-ef), [paper](https://arxiv.org/abs/2512.06636) |
| ANNiE-simple, ANNiE-quantile | Search to a turning point, then stop at a LightGBM-predicted distance budget. | [repo](https://github.com/CaucherWang/ANNiE) |
| PiP | Stops HNSW once the top-k has stayed unchanged for a tuned patience. | [repo](https://github.com/chaozhang-cs/hnsw-ada-ef), [paper](https://cs.uwaterloo.ca/~jimmylin/publications/978-3-031-88714-7_39.pdf) |
| REM-HNSW, REM-IVF | Fixed-effort baselines: one efSearch or nprobe per k and target, chosen on tuning queries. | [Faiss](https://github.com/facebookresearch/faiss) |
| LIRA | Probes learned IVF partitions whose predicted probability exceeds a tuned threshold. | [repo](https://github.com/SimoneZeng/LIRA-ANN-search), [paper](https://arxiv.org/abs/2503.23409) |
| LAET-IVF, LAET-HNSW | Predict a search budget with LightGBM and scale it by a tuned multiplier. | [repo](https://github.com/efficient/faiss-learned-termination), [paper](https://doi.org/10.1145/3318464.3380600) |
| Auncel | Estimates IVF recall from geometric curves and extends the list budget by a tuned multiplier. | [repo](https://github.com/pkusys/Auncel), [paper](https://www.usenix.org/conference/nsdi23/presentation/zhang-zili-0) |
| PCE-IVFPQ | Predicts how many IVF lists hold the k nearest neighbours; run here on IVF-Flat. | [paper](https://doi.org/10.1109/ICDE55515.2023.00246) |
| QBAT-IVF | Predicts each query's IVF list budget from two centroid-distance features. | [paper](https://research.google/pubs/qbat-model-based-query-budget-autotuner-for-clustering-based-approximate-nearest-neighbor-search/) |
| DARTH+, DARTH+LB | Predict current recall during the search and stop at the target, or at a lower quantile. | [paper](https://hal.science/hal-05566027v1) |
| PatienceEE-IVF | Stops IVF probing once a tuned share of the top-k has stayed unchanged. | [repo](https://github.com/francescobusolin/faiss_pEE), [paper](https://arxiv.org/abs/2408.04981) |
| SPANN-IVF | Scans IVF lists whose centroid is within `1 + epsilon` of the nearest centroid. | [SPTAG](https://github.com/microsoft/SPTAG), [paper](https://arxiv.org/abs/2111.08566) |
| PiP-faiss, Ada-Ef-faiss, ANNiE-simple-faiss, ANNiE-quantile-faiss | The hnswlib methods on the shared Faiss HNSW graph; not in the default `METHODS`. | same upstream as the original method |


## Adding a method
To add a new method in ENDOR, follow these steps:

1. Put the method's source and licence in `src/methods/<Method>/` and record its upstream
   repository and commit in `docs/method_repo_changes/`. Keep upstream code unchanged; document
   necessary adaptations in the method's README and `docs/DESIGN.md`.
2. Add an `endor_<method>_runner.cpp` that uses the shared `src/endor/` options, index loaders,
   query sets, preparation records and evaluation. Implement fitting on learning queries and
   tuning on tuning queries where the method needs them. PiP, REM and Auncel are starting points
   for hnswlib HNSW, Faiss HNSW/IVF and tuned IVF methods, respectively.
3. Add a `CMakeLists.txt` using `endor_executable()`, then register the build target and runner in
   `experiments/build_endor.sh` and `experiments/run_endor.sh`. Add the method, its learning-query
   count and settings to `experiments/endor.conf`; add it to the shared-Faiss build list if it links
   that library.
4. Update `scripts/tests/test_sequential_launchers.py` and check that the method runs in the integration
   suite and with the quick-test's small dataset and query counts. Run the integration suite on
   a compute node, using `experiments/slurm/test_integration.sbatch` on Slurm.
5. Add the method to this README and to the compared-methods and query-count tables in
   [DESIGN.md](docs/DESIGN.md). Document its source, dependencies, adaptations and usage in its
   own README. See [AGENTS.md](AGENTS.md#adding-a-method) for the full integration checklist.

## Takeaways

Each radar is one method, on a shared scale. The outer ring is the best value among the methods on that index, and the center is the worst.

**HNSW**

<p align="center">
  <img src="docs/assets/takeaway_radar_HNSW.png" alt="HNSW method radars" width="100%">
</p>

**IVF**

<p align="center">
  <img src="docs/assets/takeaway_radar_IVF.png" alt="IVF method radars" width="100%">
</p>

