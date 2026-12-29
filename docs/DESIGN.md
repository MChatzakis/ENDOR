# ENDOR design

In this document, we describe the design of the ENDOR benchmark, its datasets, indexes and runners.

## Datasets

Data is read through `ENDORDataLoader` in `src/endor/endor_dataloader.hpp`, from one directory per dataset
under a common root (`/path/to/datasets/processed` on the benchmark machine).
File names follow one rule: `base.<size>.fvecs`, `<stem>.<size>.fvecs` for a query split, and
`<l2.|innprod.><stem>.groundtruth.<size>.k5000.ivecs` for its ground truth. The stem is `learn`,
`tuning`, `validation` or `query` (testing); the sizes of each dataset's files are one table in
`endor_dataloader.hpp`.

| Dataset | Base vectors | Dimensions | Metric | Learning, tuning, validation from | Testing from |
|---|---|---|---|---|---|
| DEEP10M, DEEP50M, DEEP100M | first 10M, 50M, 100M of Deep1B | 96 | L2 | Deep1B's learning set | Deep1B's 10K public queries |
| GIST1M | 1M | 960 | L2 | GIST's 500K learning set | its 1K queries (all of them) |
| GLOVE1M | 1,183,514 | 100 | inner product | glove.6B word vectors | the earlier 10K GLOVE1M queries |
| T2I10M, T2I50M, T2I100M | first 10M, 50M, 100M of T2I-1B | 200 | inner product | T2I's 50M learning queries | the first 10K of its 100K public queries |
| UCASELAW7M (caselaw) | 7,414,023 | 1536 | L2 | its 89,812 single-vector query documents | the same documents |
| MSMARCO8M | 8,841,823 | 1024 | inner product | MS MARCO's 502,939 train queries | its 6,980 dev queries |

MSMARCO8M and UCASELAW7M are unit norm, and so are the queries of the T2I datasets (text embeddings), but
not its base vectors (image embeddings). GLOVE1M is not normalised: the norms of its first 20K
vectors range from 0.37 to 12.8, which makes it maximum inner product search proper. Its base
is ann-benchmarks' glove-100-angular and its queries come from glove.6B, another GloVe model.

- **GLOVE1M from Stanford's files.** ann-benchmarks' download of `glove-100-angular.hdf5`
  (`http://ann-benchmarks.com`) turns scripts away (HTTP 403), so the organizer rebuilds its
  base as ann-benchmarks' `datasets.py` builds it: from Stanford's `glove.twitter.27B.zip`, the
  100-d vectors, then all but the first 10K rows of numpy's `RandomState(1)` permutation
  (scikit-learn's `train_test_split(test_size=10000, random_state=1)`). The result is the HDF5's
  `train` set, bit for bit, and so is the HDF5's `test` set from the first 10K. GLOVE1M's earlier
  queries (`learn.10K`, `validation.10K`, `query.10K`) came from an unseeded shuffle of
  glove.6B's words; `docs/glove1m_query_rows.txt` keeps their rows in
  `glove.6B.100d.txt`, so they are rebuilt from Stanford's `glove.6B.zip`. Organized from these
  two downloads on an empty disk, GLOVE1M's base, four splits and ground truth are identical to
  the files built from the HDF5 and the earlier query files.

Every dataset has the same four query splits, written by
`scripts/dataset_organizer.py`. It downloads the raw files that are not in
its `RAW_DIR`: of DEEP and T2I only the rows it uses (the first 10M, 50M or 100M of the 1B base
vectors, which a larger dataset extends, and the first 1M learning queries), GIST1M's texmex
archive (checked against its MD5 sum), UCASELAW7M's two embedding files whole, and MSMARCO8M's
Hugging Face files, and Stanford's two GloVe zip files for GLOVE1M (below). Built from downloaded rows,
DEEP10M's base and DEEP10M's and T2I10M's four splits are identical to those built from the full
files.

A benchmark run is meant to go from start to end on one server: it prepares its data there, then
runs every method on it. The base vectors and the splits taken by row (DEEP, T2I, GIST1M,
UCASELAW7M) are the same on any server. The splits drawn at random, with seed 42 (MSMARCO8M's,
GLOVE1M's), can differ slightly with another numpy version, and the ground truth with another CPU,
BLAS or Faiss version (Faiss's float32 search rounds differently). So results are compared within
one run, never across data prepared on different servers.

| Split | File | Queries |
|---|---|---|
| learning | `learn.80K.fvecs` | the learning pool; methods take its first N rows. The first 10K are the earlier `learn.10K.fvecs`, which other projects use. |
| tuning | `tuning.1K.fvecs` | |
| validation | `validation.1K.fvecs` | the first 1K of the earlier validation file |
| testing | `query.<size>.fvecs` | all the official queries: 10K on DEEP and GLOVE1M, 1K on GIST1M, 6,980 on MSMARCO8M; on caselaw, the 1K rows 12K–13K of its query documents, which are in no particular order |

- **Testing sample.** A run searches `TESTING_QUERIES` testing queries (1K by default): the rows
  with the smallest `splitmix64(row)` (`ENDORDataLoader::query_rows` in `endor_dataloader.hpp`), in file
  order. So the sample is the same for every method, a smaller sample is part of a larger one,
  after excluding cross-split duplicates. Every other split is read from its first eligible rows.

- **Overlap filtering.** Existing files contain one DEEP learning/testing overlap and eight
  GIST1M learning/validation overlaps. ENDORDataLoader filters exact duplicate vectors at read time:
  learning takes priority over tuning, then validation; testing excludes every vector in those
  preparation files. Comparisons use the entire files, independent of a method’s learning count.
  File contents and original row IDs stay intact. When fewer eligible rows remain than requested,
  the runner logs the reduced count and writes it into result metadata.
- **Reproducible.** The splits are fixed row ranges or seeded samples, so a rerun writes the same
  files. GLOVE1M's earlier shuffle is lost except in its earlier processed files, which are
  therefore inputs to the organizer and must be kept.
- **Scalability.** The three DEEP datasets share their query splits; only the base and the
  ground truth differ.
- **Ground truth.** The 5000 nearest neighbours of each query, by exact search with Faiss, for
  the dataset's metric (`L2` or `inner-product`, as passed to `ENDORDataLoader`).

`ENDORDataLoader` names a query set `<split>-<workload>`:
- **Splits:** `learning`, `tuning`, `validation` and `testing`.
  Methods fit models on `learning`, tune their settings on `tuning`, and search the chosen
  settings on `validation` and `testing`.
- **Workloads:** the query sets above form the `default` workload, as in `learning-default` or
  `testing-default`. The default generated workloads are `easy`, `medium`, `hard` and `veryhard`, as in
  `testing-hard`. `TESTING_WORKLOADS="default easy medium hard veryhard"` selects the testing sets.
  The optional `veryveryhard` and `veryveryveryhard` bands are commented out in the generator and config.
  Learning, tuning and validation always use default files. Entirely absent generated workloads
  are skipped with a message; incomplete query/ground-truth pairs are errors.

### Generated workloads of controlled hardness

`scripts/query_generator.py` uses
[hephaestus](https://github.com/Cecca/hephaestus) (installed with pip at commit e860de8b, see
`requirements.txt`) to generate testing workloads of chosen
hardness, for the datasets of `WORKLOAD_DATASETS` (GLOVE1M and DEEP10M);
`scripts/dataset_organizer.py` runs it once a dataset's own ground truth is there. Methods learn and tune on the default workload as usual, and are tested on
`testing-easy`, `testing-medium`, `testing-hard` and `testing-veryhard`, to see how declarative recall holds when
the hardness of the queries shifts. It runs on DEEP10M (L2) and GLOVE1M (inner product).

- **Hardness measure.** Hardness is measured by relative contrast (RC): the mean distance from
  the query to the base vectors, divided by the distance to its 10th nearest neighbour (as
  hephaestus computes it). Lower RC is harder.
- **Bands.** A workload is a band of percentiles of the RC of the dataset's first 1,000
  official testing queries: 85th to 95th for `easy`, 45th to 55th for `medium`, and 5th to 15th
  for `hard`. Bands rather than single targets, because GLOVE1M's RC range is so narrow that
  targets 1% apart would overlap.
- **Very hard.** On so narrow a range `hard` is barely harder than `easy` (GLOVE1M's hard band
  is RC 1.192 to 1.197, its easy band 1.217 to 1.224), so `veryhard` is harder than the official
  queries: RC from 1 + 0.70 (p1 - 1) to 1 + 0.80 (p1 - 1), p1 the 1st percentile of their RC,
  which is below all of them on both datasets (RC 1.41 to 1.46 on DEEP10M, 1.13 to 1.15 on
  GLOVE1M). Measured on 40 queries (recall 0.95 at k=10 on the shared Faiss HNSW and IVF), it
  needs 6 times `hard`'s median HNSW distance computations and 4 times its nprobe on DEEP10M, and
  twice its HNSW work on GLOVE1M, whose IVF needs every list already for `hard`. Lower bands are
  out of GLOVE1M's reach (its queries stop at RC 1.146), and on DEEP10M leave many queries short
  of recall 0.95 at efSearch 5000 (10% at 0.45 to 0.55, 82% at 0.20 to 0.30, against 2.5% here).
- **Generation.** Each query starts from an official testing query (of five random ones outside
  the band, the one closest to it), and hephaestus's gradient method moves it until its RC is in
  the band (up to three starts of 200 steps). Hephaestus's own start, a random base vector,
  left many queries on top of that vector and often could not reach the easy band. So the
  queries stay in the distribution of the official ones, and only their hardness differs. The
  step size is a tenth of the base vectors' root-mean-square coordinate (hephaestus's default,
  1.0, suits pixel values).
- **Inner product.** Hephaestus's Angular distance (1 - <q, x> with unit-norm q) ranks base
  vectors like inner product, but needs base norms of at most 1. The generator gets the base
  vectors divided by their largest norm, which keeps every query's neighbours; each generated
  query then gets its start's norm back, and the ground truth uses the original vectors.
- **What it writes.** 1,000 queries per workload with their exact ground truth (5000
  neighbours, ids and distances), in `<dataset>/generated/`: `query.<workload>.fvecs`,
  `query.<workload>.rc.txt` (each query's RC), `rc_targets.txt` (the bands) and
  `<l2.|innprod.>query.<workload>.groundtruth.k5000.{ivecs,fvecs}`. Files already there are
  kept: a rerun generates only the missing workloads (each has its own seeds, and the bands are
  recomputed identically), and redoes the sanity check if it does not cover every workload.
- **Sanity check.** An in-memory Faiss HNSW index with the benchmark's M and efConstruction
  counts, for each generated query, the distance computations of the smallest efSearch whose
  recall@10 reaches 0.95. The mean and the median must grow from easy to veryhard, within 5%. For
  reference, it reports the same for the official queries in each band (none are in veryhard's). Written to
  `generated/sanity_hnsw.txt`.
- **ENDORDataLoader.** It finds generated files with the same naming rule, for any workload name.
  For a dataset whose files have not been generated, loading one fails with "Cannot open".

## Indexes

Methods built on the same kind of index search the same built index, so differences in recall
and cost come from the stopping rule, not from the graph or the partitions. A method keeps the
copy of the index library it ships with when it changes the search code inside it: ConANN's
faiss fork, Quake's bundled faiss 1.8, PatienceEE's faiss 1.7.4 fork, DARTH's faiss fork,
and the hnswlib copies of Ada-Ef, ANNiE and PiP. Merging those would mean porting every method
onto one version and one search loop, and each method would stop being "upstream plus the
changes listed here". Methods that only call faiss, or whose Endor port reimplements the
stopping rule on top of it, share one stock faiss in `src/commons/faiss/`: REM, LAET, Auncel,
LIRA, PCE-IVFPQ and QBAT-IVF.

- **HNSW in hnswlib.** One index per dataset and parameter setting, in hnswlib's file format,
  built once and loaded by every hnswlib-based method. Ada-Ef's, ANNiE's and PiP's copies of hnswlib
  read and write this format unchanged.
- **HNSW in faiss.** One faiss `IndexHNSWFlat` per dataset and parameter setting, shared by the
  faiss-based HNSW methods (and the -faiss variants of Ada-Ef, ANNiE and PiP) and built with exactly the parameters of the hnswlib index (table
  below). Graphs are not converted between the two libraries. The libraries still build different graphs from the same parameters (their random
  level assignment and insertion order differ), so HNSW methods on the same library search
  identical graphs, and methods on different libraries search equally parameterised ones.
- **IVF.** One faiss `IndexIVFFlat` per dataset, `nlist` and metric, read by every IVF method. A method whose partitions are part of the method (LIRA) builds its own,
  and the shared IVF with the same `nlist` is reported next to it.
- **Builds and measurements.** All methods use the same compiler flags and instruction set
  (`-O3 -march=native`; the benchmark machine has AVX2, no AVX-512), and every search runs on
  one thread, `SEARCH_THREADS` of them at a time. Results report distance
  computations next to latency, since on a shared index the count does not depend on a
  library's distance kernels, nor on how many queries run at once.

| HNSW parameter | hnswlib | faiss |
|---|---|---|
| Neighbours per node, upper levels | `M` | `M`, as `IndexHNSWFlat(d, M)` |
| Neighbours per node, level 0 | `2·M` (fixed) | `2·M` (fixed) |
| Level multiplier | `1/ln M` (fixed) | `1/ln M` (fixed) |
| Construction beam | `ef_construction` (default 200) | `hnsw.efConstruction` (default 40, so always set it) |
| Metric | `L2Space` / `InnerProductSpace` | `METRIC_L2` / `METRIC_INNER_PRODUCT` |

Built indexes live in the index cache, `index/` at the repository root, ignored by git (see
[Index cache](#index-cache)). The first runner that needs an index has it built, and every other
method of that library and index type loads the same file. Every shared index (IVF, Faiss HNSW
and hnswlib HNSW) is built by the index builder (`src/endor/index_builder/`), a small program
linked to the shared Faiss and using PiP's hnswlib copy, whatever copies the runner itself links:
an index is built the same way whichever method needs it first. Instead,
`experiments/create_all_indexes.sh` can build all three ahead of the runs: its program
(`src/endor/index_builder/endor_create_all_indexes.cpp`) calls the runners' loaders, so it writes
the same files. Every runner validates shared index contents when loading them.

How each method uses the shared indexes:

| Method | Index | Change |
|---|---|---|
| Ada-Ef | Shared hnswlib HNSW | Load the shared index instead of building one; the file format already matches. Its database statistics and score → ef table are computed on that index. Runs on inner-product datasets only (see [L2 adaptations](#l2-adaptations)). |
| ANNiE | Shared hnswlib HNSW | Upstream searches a graph with only a base layer (built with `addPointPlain_with_id`). Here it descends the upper layers of the shared HNSW to an entry point, then runs both phases on level 0. Labels, turning points, clustering coefficients and models are recomputed on the shared graph. This is a deviation from upstream. |
| ConANN | Shared IVF | Uses the common ENDORDataLoader splits, and scores by the dataset's metric (see [L2 adaptations](#l2-adaptations)). |
| Quake | Shared IVF | Converts the shared IVF into its own partitions and checks that the conversion keeps every centroid, list, vector and ID. Keeps its bundled faiss 1.8; its APS candidates are the `IVF_NPROBE` nearest lists, not its native 10% of nlist; corrects the extra square root in the L2 cap formula. |
| PatienceEE | Shared IVF | Searches the shared IVF file with its faiss 1.7.4 fork, which reads it (see [Index cache](#index-cache)). The fork's HNSW early exit is not used. Neither the first list nor an incomplete top-k counts as stable (upstream counted both). |
| LIRA | Its own learned partitions | Keeps its index, since the redundant partitions are the method. |
| LAET | Shared IVF; faiss HNSW with the shared parameters | Ported onto the shared Faiss (`src/commons/faiss`); loads the shared files directly and tunes a multiplier per target. |
| Auncel | Shared IVF | Ported onto the shared Faiss; loads the shared IVF directly. |
| PCE-IVFPQ | Shared IVF | Runs PCE-Net on the shared IVF-Flat (the paper's PCE-IVF-Flat configuration), without product quantization or HBK-means, which is not in the authors' archive. |
| QBAT-IVF | Shared IVF | Predicts each query's budget on the shared IVF-Flat; the paper evaluated ScaNN and Faiss IVF-PQ. |
| DARTH | Shared IVF; shared Faiss HNSW | Searches the shared files with its own Faiss fork. Like every runner, it has a missing index built by the index builder. |
| PiP | Shared hnswlib HNSW | Loads the same index file as Ada-Ef and ANNiE. |
| REM-HNSW | Shared Faiss HNSW | Builds or loads `IndexHNSWFlat` in the common cache, validates all row IDs/vectors and construction parameters, and tunes bounded efSearch. |
| REM-IVF | Shared IVF | Uses the same stock Faiss library as REM-HNSW and the same IVF file as Quake and ConANN; validates all list vectors/IDs and tunes bounded nprobe. |
| SPANN-IVF | Shared IVF | Ranks the shared IVF's centroids with the shared Faiss and scans the lists SPANN's pruning rule keeps. SPANN's own index (SPTAG) is not used. |

### Index cache

```text
index/<library>-<index type>/<DATASET>/<parameters>_<metric>.index
```

For example:

- `index/hnswlib-hnsw/GIST1M/M64_efC500_l2.index`
- `index/faiss-hnsw/GIST1M/M64_efC500_l2.index`
- `index/faiss-ivf/GIST1M/nlist2048_l2.index`

How the cache works:

- **Location.** `index/` sits at the repository root and is ignored by git. `--index_dir`
  points elsewhere.
- **Reuse.** The first runner that needs an index has it built (by the index builder), and every
  later runner of the same library and index
  type loads the same file. One hnswlib HNSW per dataset and parameter
  setting serves Ada-Ef, ANNiE and PiP. One faiss HNSW serves REM-HNSW, LAET-HNSW and DARTH+-HNSW.
  One faiss IVF serves Quake, ConANN, REM-IVF, LAET-IVF, Auncel, PCE-IVFPQ, QBAT-IVF,
  DARTH+-IVF, PatienceEE-IVF and SPANN-IVF.
- **Method-specific indexes.** A method whose index is part of the method, such as LIRA's
  learned redundant partitions, keeps it with its other preparation artifacts.
- **One build procedure.** Every build inserts the base vectors labelled with their row numbers.
  The parameters in the file name are the only settings that differ between indexes.
- **Sequential creation.** The current method finishes building and validating
  an index before the next method can reuse it. No index file lock is needed.
- **Timing.** Building or loading the index is a preparation step. It never counts in search
  times. An index's build time is its construction alone (training and adding the vectors), not
  loading the vectors nor writing the file; the build saves it next to the index, in
  `<index>.build_seconds`, with the build's peak memory (the runner and the index builder, in
  MiB) in `<index>.build_memusage`. Indexes built before November 12, 2026 have no
  `.build_memusage`.
- **Library versions are compatible (checked).** Every copy of a library reads index files
  written by every other copy, so the cache key has no version.
  - **faiss.** The copies are 1.7.4 (PatienceEE), 1.8 (Quake), 1.9 (ConANN's fork) and 1.15
    (REM, LAET, Auncel, LIRA and PCE-IVFPQ).
    - Files written by 1.9.0 and 1.15 were read by both: `IndexIVFFlat` with L2 and with inner
      product, and `IndexHNSWFlat`. All pairs loaded identical structures: centroids, inverted
      lists, the graph, and the stored vectors.
    - LIRA's partition indexes, which Python's faiss 1.9.0 wrote until 2026-11-16 (1.15 writes
      them since), load in 1.15 and search identically: on GLOVE1M, 1,000 testing queries at ten thresholds gave bit-identical
      probabilities, distance counts, IDs and scores with 1.9 and 1.15.
    - The other copies were checked by their code. ConANN's fork reads and writes like stock
      1.9.0. PatienceEE's 1.7.4 and Quake's 1.8 differ from 1.9 only in index types DR-Bench does
      not use, and in HNSW's deprecated `upper_beam` field, which takes the same 4 bytes in
      every version.
  - **hnswlib.** PiP's and ANNiE's copies (and REM's former hnswlib copy) read each other's files,
    and write byte-identical files from the same inserts. Ada-Ef's copy has the same save and load code
    as PiP's.
- **Build settings are explicit.** The library versions differ in defaults, for example
  k-means iterations for IVF training (10 in old faiss 1.5.2, 25 in newer versions) and HNSW's
  `efConstruction`. So every build sets all of its training and construction parameters
  explicitly, and an index does not depend on which method built it first. From the same
  data, faiss 1.9.0 and 1.15 build identical IVF indexes. HNSW graphs differ between
  versions, which the shared file avoids.
- **Build threads.** The index builder uses `INDEX_THREADS` threads (128), in OpenMP and BLAS. Two
  builds need not be byte-identical, so each dataset's indexes are built with the same settings
  and `INDEX_THREADS`, which is not in the file name. On GLOVE1M:
  - Faiss HNSW inserts in a fixed order whatever the threads: 8 and 48 threads built the same
    graph.
  - IVF: the OpenMP thread count changed nothing, but threaded OpenBLAS gave different k-means
    centroids (each thread count repeats exactly).
  - hnswlib HNSW: the first vector is inserted alone, the others in parallel, so the levels and
    links vary slightly between builds.

### Index parameters: pilot measurements

The index settings must let plain search reach recall 0.99 or more, so that every recall target
is reachable. Before the settings were fixed, pilots measured mean recall over 1,000
`learning-default` queries at k = 10, 50 and 100.

The benchmark now builds HNSW with M = 64 and IVF with nlist = nprobe = 2048 (`experiments/endor.conf`), for better
indexes on the larger datasets; the pilot below used the earlier settings.

**HNSW** (hnswlib, M = 32, efConstruction = 500, the settings chosen then). The table gives the
smallest efSearch, on a grid up to 5000, that reaches mean recall@50 of 0.99, 0.995 and 0.999:

| Dataset | Index in the pilot | 0.99 | 0.995 | 0.999 | Recall@50 at efSearch 5000 |
|---|---|---|---|---|---|
| DEEP10M | Full | 300 | 500 | 1000 | 1.0000 |
| GIST1M | Full | 750 | 1000 | 5000 | 0.9993 |
| GLOVE1M | Full | 1500 | 2000 | 5000 | 0.9994 |
| T2I10M | Full | 2000 | 5000 | > 5000 | 0.9973 |
| UCASELAW7M | First 1M vectors | 200 | 300 | 1000 | 0.9999 |
| MSMARCO8M | First 1M vectors | 500 | 750 | 3000 | 0.9996 |

- **Smaller pilots for the text datasets.** Building HNSW on the full UCASELAW7M and MSMARCO8M
  would take hours, so their pilots used the first 1M vectors, with ground truth recomputed for
  that prefix. On DEEP10M, the full index needed 1.5 to 2 times the efSearch of its 1M prefix.
- **Other k.** At k = 100, 0.99 needs at most efSearch 3000 on every dataset (T2I10M and
  GLOVE1M); at k = 10 it needs less. k = 250 and k = 500 were not measured.

**IVF** (`IndexIVFFlat`; `nlist` 1024 for the 1M datasets and 4096 for the larger ones, about
√N). The table gives the smallest `nprobe` that reaches mean recall@50 of 0.99, 0.995 and 0.999,
and the share of the base vectors scanned at 0.99. Probing every list is exact search, so IVF
always reaches 1.0; what matters is how far below a full scan 0.99 is.

| Dataset | nlist | 0.99 | 0.995 | 0.999 | Scanned at 0.99 |
|---|---|---|---|---|---|
| DEEP10M | 4096 | 128 | 192 | 384 | 3% |
| GIST1M | 1024 | 128 | 192 | 256 | 18% |
| GLOVE1M | 1024 | 896 | 1024 | 1024 | 88% |
| T2I10M | 4096 | 256 | 384 | 768 | 6% |
| UCASELAW7M | 4096 | 256 | 384 | 896 | 7% |
| MSMARCO8M | 4096 | > 768 (0.989 at 768; pilot running) | | | > 18% |

On GLOVE1M, IVF reaches 0.99 only by scanning nearly the whole dataset. GLOVE1M is unnormalised
inner-product data, and adding lists does not help with that.

## Runners

> Implemented for all twenty variants, including PatienceEE-IVF, SPANN-IVF and QBAT-IVF.

Every method in the comparison takes part through exactly one program, its runner:

```text
src/methods/<Method>/endor_<method>_runner.cpp  ->  endor_<method>_runner
```

`<method>` is the method's name in the comparison, in lower case with `-` written as `_`. For
example, `src/methods/REM/endor_rem_hnsw_runner.cpp` and `src/methods/LAET/endor_laet_ivf_runner.cpp`.
Variants of one code base are separate methods, with their own runners in the shared source
directory (see [Compared methods](#compared-methods)).

The runner is the method's only interface to the rest of DR-Bench. The scripts in `experiments/`
call it, and the benchmark in `src/endor/` reads only the CSV files it writes. The runner fills
those files using the measure functions in `src/endor/endor.hpp`. Behind that
interface each method still runs its own code: its library fork, its search loop, its models
(see [Indexes](#indexes)). The runner connects that code to the shared inputs and outputs, and
adds nothing to the search itself.

### What a runner does

1. **Parses its options**: the common options below, each given as `--name value`. Every
   option is required and there are no defaults in C++; a missing, repeated or unknown option
   stops the runner with its name.
2. **Loads the data** through `ENDORDataLoader` (`src/endor/endor_dataloader.hpp`). It never reads dataset
   files itself, so every method sees the same base vectors, splits and ground truth.
3. **Gets the index.** It first looks in the [index cache](#index-cache) for an index of the
   same library, index type, dataset, metric and parameters. If the index is there, it loads it.
   If not, it builds the index with the method's own copy of the library and saves it to the
   cache, so it is built only once.
4. **Prepares the method separately for each k**: fitting models on the `learning` split and
   tuning parameters for each recall target on the `tuning` split, as the method needs (see
   [Preparation](#preparation) and [Datasets](#datasets)). The index is shared by every k. The
   learning queries are loaded for each k's fitting only, and everything else that only
   preparation needs (traces, score tables, training rows) is released once every target of
   that k is fitted and tuned, before that k is searched, so that `memusage` counts only what
   search needs.
5. **Searches.** For each k and each recall target, it searches the chosen setting on every
   `validation` query, then on every `testing` query, `SEARCH_THREADS` queries at a time, each
   on its own thread. The shared loop `evaluate()` in `src/endor/endor_runner.hpp` does this
   for every method: it times only the method's answer to one query, then scores it and writes
   the row.
6. **Writes four files per setting and split**: one row per searched query, the returned IDs,
   one row per preparation step, and JSON metadata (see [Result files](#result-files)).

### Preparation

- **Fresh preparation per sweep.** Every launcher invocation creates a new sharing scope.
  ANNiE variants share their identical preparation inputs, while DARTH+ variants of the same
  index kind share traces, regression models and intervals. Different objectives train separately.
  LIRA reuses its k-independent inputs within the invocation; labels, model training and learned
  redundant partitions are still rebuilt for every k. No preparation crosses launcher invocations;
  direct runner calls have their own scope. Shared indexes remain reusable across launches.
- **Methods without a native recall target are tuned extensively.** During preparation they
  get one parameter value per (recall target, k), tuned on the `tuning` split:
  - LAET: its multiplier;
  - LIRA: its probing threshold;
  - PiP: its saturation and patience;
  - Auncel: its hand-tuned `multiplier` and `std_m`;
  - PCE-IVFPQ: the scaling factor of its predicted nprobe;
  - QBAT-IVF: the factor on its predicted budget;
  - PatienceEE-IVF: its patience and tolerance;
  - SPANN-IVF: its pruning epsilon.

  The criterion is the same as REM's: the cheapest setting whose mean recall over the tuning
  queries reaches the target.
- **LightGBM models** (ANNiE's, LAET's and DARTH+'s) train in the runner itself, with LightGBM's
  C API, so their training time and memory are the training's own. ANNiE's and LAET's trainers
  (`src/methods/ANNiE/endor_annie_train.hpp`, `src/methods/LAET/endor_laet_train.hpp`, on
  `src/endor/endor_regression.hpp`) replaced Python scripts on 2026-11-16: started in a
  subprocess, those spent seconds starting the interpreter and gigabytes of CSV on the larger
  datasets, which the steps' `seconds` and `memusage` counted. Given the scripts' inputs, the
  C++ trainers write the same model files as the scripts did on the same LightGBM library.
- **PCE-Net** (PCE-IVFPQ) trains in the runner too, with libtorch, PyTorch's C++ library
  (`src/methods/PCE-IVFPQ/endor_pce_train.hpp`), which replaced its Python script
  (`endor_train.py`) on 2026-11-16 for the same reason. The port repeats the script's
  operations: numpy's random permutation of the held-out rows and its float32 means and standard
  deviations, the layers created in PyTorch's order after the same seed, the DataLoader's random
  draws, `torch.optim.Adam`'s CPU step and the trainer's schedule and early stopping. Given the
  script's rows, it writes the same files as the script did with PyTorch 2.10.0, bit for bit.
  That needs PyTorch's BLAS: libtorch exports MKL's `sgemm_`, and so does the OpenBLAS that the
  shared Faiss links, so the runner links libtorch first, and the first library loaded serves
  both. Faiss calls no BLAS in this runner (single-query searches), so its results are unchanged.
  Quake, LIRA and PCE-IVFPQ link the same libtorch, from `build/venvs/torch`.
- **LIRA's partitions and probing model** train in the runner too
  (`src/methods/LIRA/endor_lira_train.hpp`, with libtorch and the shared Faiss), which replaced
  its Python script (`lira_e2e.py`) on 2026-11-16. Besides PyTorch's operations, the port
  repeats numpy's random sample and float32 centroid distances and scikit-learn's
  StandardScaler (`src/endor/endor_numpy.hpp`, compiled without fused multiply-adds, which
  numpy does not use). Given the script's k-means, it writes the same model files as the script,
  bit for bit. The k-means is the shared Faiss's (1.15, on libtorch's BLAS, since the runner
  links libtorch first), where the script ran faiss-cpu 1.9.0 with its own BLAS: on samples of up
  to 10K vectors the comparisons found the same partitions, and on a 100K-vector sample a few
  points that are equally near two centroids moved, so the partitions differ slightly.
- **No runner starts Python.** The trainers that were Python scripts (ANNiE's, LAET's, LIRA's
  and PCE-Net's) run in the runners, so each method has one entry point and its preparation is
  measured in one place.
- **Run workspaces, `work/`.** Each runner creates a new `work/<DATASET>/run-XXXXXX/`
  directory. `ENDORPreparation::build` always executes. Explicit `build_shared` calls use a
  manifest under the launcher's fresh `work/sweep-XXXXXX/` scope (or the runner's own workspace
  when called directly). Keys include the source fingerprint, all runner options and the
  dependency identities supplied by the method. A manifest verifies the complete key, producer
  path and original cost; it is published only after a successful build. Hash collisions fail
  validation. Each key has its own artifact path. Retain producer workspaces with consumer results.
- **Sequential runs.** Methods remain sequential. Shared manifests need no interprocess locking
  within this launcher; separate launcher invocations have distinct scopes. Parallel preparation
  workers finish before publication. Failed outputs cannot become reusable artifacts.
- **Costs and results.** New preparation records `reused=0`; consumers of shared artifacts record
  `reused=1` and retain the producer's measured cost, like shared indexes. This includes a method's
  required dependencies in its standalone setup cost. To measure actual aggregate work,
  count each `(step, artifact)` once when aggregating. Result filenames name only the setting
  (see [Result files](#result-files)), so a rerun into the same results folder replaces that
  setting's files; the JSON records the workspace that wrote them as `run_directory`. The files
  of one evaluation are renamed into place together once all its queries are done, so an
  interrupted rerun leaves the previous ones untouched.

### Tuning

PiP, PiP-faiss, LIRA, LAET-IVF, LAET-HNSW, Auncel, PCE-IVFPQ, QBAT-IVF, PatienceEE-IVF and SPANN-IVF use
[`endor_tuning.hpp`](../src/endor/endor_tuning.hpp). For each k, run the finite grid
on **tuning** queries and record its mean ID recall and mean distance work.
For each recall target choose the least distance work among settings meeting it.
If none meets it, choose the best observed recall, break ties by distance work,
and write `target_reachable=0`. This is a mean-tuning-recall objective; validation
and testing recall and each query's shortfall are reported independently, without
a guarantee. REM uses the same objective with a binary search over its effort, on its tuning
queries.

**Tuning targets.** A deployment of a method with a per-target setting needs one for every
target it may be asked for, not only for those a benchmark evaluates. So every such method
prepares the **tuning targets** (`TUNING_TARGET_RECALLS`, 0.05 to 0.95 in steps of 0.05 and
0.99, with `TARGET_RECALLS` added; `--tuning_target_recalls`) and searches the validation and
testing queries with the settings of `TARGET_RECALLS` only:

- REM's binary search runs for every tuning target (`recall_effort.txt`).
- The methods with one grid per k (PiP, PiP-faiss, LIRA, LAET, PCE-IVFPQ, PatienceEE-IVF,
  SPANN-IVF) write the choice of every tuning target to `tuned_targets.csv`
  (`select_targets()`), a preparation step next to `tuning.csv`.
- Auncel and QBAT-IVF tune a grid (and QBAT-IVF trains a model) for every tuning target,
  ConANN calibrates a threshold for each, and the ANNiE methods (ANNiE-simple, ANNiE-quantile and
  their -faiss variants) fit labels, a turning point and a budget model for each. Every evaluated
  result lists the preparation steps of the tuning-only targets too (`merge_steps()`), so that its
  `_preparation.csv` holds the whole setup; aggregating each `(step, artifact)` once counts every
  target's once. (Until 2026-12-20, ANNiE fitted the evaluated targets only.)

The grids reach the lowest tuning target where a method can: small settings that stop after one
list or a few graph distances are in each grid (below). Some methods have a floor of their own:
PatienceEE scans at least two lists (its patience counts lists after the first), REM-HNSW and
PiP's ordinary-HNSW candidates search at least efSearch = k, and SPANN's epsilon 0 scans the
nearest list. A tuning target below a method's floor gets its cheapest setting.

| Method | Candidate grid (`METHOD_SETTINGS` in `experiments/endor.conf` lists every value) |
|---|---|
| PiP, PiP-faiss | efSearch 10 to 5000 (raised to k, at most the ceiling) × patience 1 to 300 × saturation .5 to 1; also ordinary HNSW (patience disabled) at each efSearch |
| LIRA | Probability threshold: -1 (all partitions), 0 to .99, then .995, .9975, .999, .9995, .9999 and 1 (no partition) |
| LAET IVF/HNSW | Prediction point (IVF: 1, 2, 4, 8 lists; HNSW: 50 to 1000 layer-zero distances, at most a quarter of the cap), each with its own model × budget multiplier .01 to 64, and the effort cap |
| Auncel | Scan multiplier: 1 to 16, nprobe cap; uncertainty margin: -2 to 2 standard deviations |
| PCE-IVFPQ | Scaling factor of the predicted nprobe: .001 to .175, then .2 to 6 in steps of .025 (wider and finer than the authors' .4 to 4.95), nprobe cap |
| QBAT-IVF | Factor on the predicted budget: .05 to 8 (1 is QBAT as published), nprobe cap |
| PatienceEE-IVF | patience (lists): 1 to 1024; tolerance: .1 to 1, at nprobe = the ceiling; also plain IVF (patience disabled) |
| SPANN-IVF | pruning epsilon: 0 to 3, at nprobe = the ceiling; also no pruning (epsilon -1) |

Duplicate candidates are removed. Auncel's search itself uses the requested
recall, and QBAT-IVF has one model per target, so their entire grids are evaluated separately for
each tuning target. The other methods share their grid measurements across targets. Each output
includes the selected parameters, tuning recall/work and `target_reachable`; its
preparation CSV links to the complete recorded `tuning.csv`.

Tuning reuses exact capped results when another setting must produce the
same search: LAET's larger multipliers after a query reaches its effort cap,
PCE-IVFPQ's and QBAT-IVF's larger factors after a query scans every list, and Auncel's full scans
across margins/targets. Recall and work still describe
every candidate on every tuning query. All validation, testing and timing
searches execute normally.

Candidates are evaluated one after another; within a candidate, `SEARCH_THREADS` tuning
queries are searched at a time (`for_each_query()` in `src/endor/endor_runner.hpp`), each
with private search state. Each query's whole hits and distance count are added in query
order, so the measured recall and work do not depend on the thread count. REM's effort
search measures each effort the same way. PiP's disabled-patience candidate uses ordinary HNSW.
Reported recall remains strict ID recall, including differences at almost-tied boundaries.

The grids above, and every other setting of a method, are its entries in `METHOD_SETTINGS`
(`experiments/endor.conf`). LAET, Auncel, DARTH+, PCE-Net and LIRA's MLP fit on **learning** queries,
and REM builds its mapping on them. LIRA's k-means partitions train on a deterministic sample of
`LIRA_BASE_FRACTION` of the base vectors (1%, as `LIRA_largescale.py`; at least `IVF_NLIST`); it
retains learned redundancy instead of using the shared IVF. `LIRA_EPOCHS` and `LAET_ROUNDS` set LIRA's epochs and
LAET's boosting rounds. LAET retains the original nearest-neighbor work label and tunes its
resulting search against recall@k. LAET-HNSW's layer-zero search is bounded by `HNSW_EF_SEARCH`, as
plain HNSW, and stops at its learned budget of layer-zero distances, checked after every distance;
`LAET_MAX_DISTS` is only a guard on that work, above a full efSearch search. Total reported
distance work also includes upper layers. See the method READMEs for
adaptation details.

### Queries per method

One rule for every method:
- **Learning.** Everything a method fits that does not depend on the recall target (models,
  curves, mappings) comes from the learning pool: the first N rows of `learn.80K.fvecs`.
- **Tuning.** Settings chosen for each recall target come from the 1K tuning queries, with the
  search in [Tuning](#tuning).
- **Validation and testing.** Validation queries only show how fitting and tuning went; nothing
  is fit or tuned on them. Testing queries are the evaluation and are never seen before it.
- **N.** Each publication's count, capped at the 80K pool, and the same on every dataset and
  base size.

| Method | Learning (first N) | Tuning (1K) | Publication's setting | Deviation |
|---|---|---|---|---|
| Quake | — | — | None: its recall estimate needs no offline tuning | — |
| REM-HNSW / REM-IVF | — | 1K: the recall-to-effort mapping | 1K validation queries from the learning set (DARTH's protocol) | — |
| ConANN | 1K: the regularization, which does not depend on the target | the threshold of each target | Threshold calibrated on half the query set (5K; 500 on GIST), regularization fit on another 1K | Threshold calibrated on 1K queries, so more conservative |
| Ada-Ef | 200 | — | 200 base vectors as stand-in queries for the ef table; 200, 1K and 5K compared, 200 the best trade-off | Learning queries instead of base vectors |
| ANNiE-simple / -quantile | 80K | — | 100K training queries (upstream code), sampled from a Gaussian mixture fit to the base vectors when a dataset has no learning set, and selected to be even across difficulty (see [ANNiE's training queries](#annies-training-queries)) | Capped at 80K; the learning pool as it is, with no selection by difficulty |
| PiP | — | efSearch, patience and saturation | None: saturation (90–100%) and patience set by hand | Chosen per target on tuning queries, with efSearch too |
| LIRA | 80K: the probing model, labelled with the partitions that hold each query's ground-truth neighbours | the probability threshold | Base vectors as training queries: all on 1M datasets (SIFT, GloVe), 1% on 50M ones; a 10% sample did about as well as all | Learning queries instead of base vectors for the model; its k-means and redundant partitions still use the base sample |
| LAET-IVF / LAET-HNSW | 80K, for each prediction point | the prediction point and budget multiplier | 1M training queries (0.5M on GIST); multiplier tuned by binary search per target, at a fixed prediction point. Auncel's comparison trained it on 5K queries; DARTH tuned it on 1K. | Capped at 80K; the prediction point is tuned too |
| Auncel | 5K: its curves | scan multiplier and uncertainty margin | Half the query set (5K; 500 on GIST) to fit its curves | — |
| PCE-IVFPQ | 80K: PCE-Net, one row per query with a random k, labelled from its ground truth | the scaling factor | The datasets' learning sets (100K on SIFT, 500K on GIST, 50K on DEEP and Text-to-Image), with k drawn from 1 to 100; scaling factor raised in steps of 0.05 until the target | Capped at 80K; k drawn up to the largest benchmark k |
| QBAT-IVF | 8K: one model per k and target, each query labelled with the fewest lists that reach the target | the factor on the predicted budget | 80% of each dataset's query set (8K on BigANN and Text2Image, 800 on Cohere and OpenAI); 5-10% of the queries already sufficed in its study | The factor is Endor's (QBAT has none); 1 is QBAT as published |
| DARTH+ / DARTH+LB (HNSW, IVF) | 10K: the models, and the prediction intervals of each target from the same training traces | — | 10K training queries, with prediction intervals from 1K validation queries (HNSW) or the training traces (IVF) | Intervals from the training traces on both indexes |
| PatienceEE-IVF | — | patience and tolerance | Rule only: patience and tolerance set by hand (patience 7-14 lists, tolerance 0.95, on MS MARCO); its exit classifier, not used here, trains on 63K MS MARCO queries and validates on 31K | Chosen per target on tuning queries |
| SPANN-IVF | — | the pruning epsilon | None: epsilon and the posting cap set by hand per experiment | Chosen per target on tuning queries |

A dash means the method does not use that split. Every method searches the 1K validation
queries and the same 1K sample of the testing queries.

**Quantile levels.** ANNiE-quantile and DARTH+LB aim at the same 90% coverage. ANNiE-quantile
predicts the 0.9 quantile of the distance budget (`ANNIE_QUANTILE`), and DARTH+LB the 0.1
quantile of recall (`DARTH_LOWER_QUANTILE`).

The learning counts are `LEARNING_QUERIES` in `experiments/endor.conf`.

#### ANNiE's training queries

Upstream ANNiE chooses its training queries by difficulty (`build_workloads.py`, removed with
its other scripts; it is at the commit in
[ANNiE.upstream.json](method_repo_changes/ANNiE.upstream.json)):

1. It labels a large candidate pool (5M queries, from the Gaussian mixture when a dataset has no
   training set) and the dataset's real query set with the distance work each query needs.
2. It drops candidates harder than the 99th percentile of the real queries' labels, and the
   easiest 0.001%.
3. It splits the rest into 20 equal-width bins of label and takes 100K training queries evenly
   across them, borrowing from the nearest bins when one is short. Its own test set is 100
   queries per bin.

So its training set holds many more hard queries than a random sample, and none above the real
queries' 99th percentile. `annie-train.py` reads the plain training set (its first 100K) by
default and other sets by name, and its file names do not match the ones `build_workloads.py`
writes, so the code does not show which set the published models used.

Endor's ANNiE trains on the first 80K learning queries as they are, like every other method; the
trainer drops only labels at the 200,000 cap. The selection is not ported because:
- **It reads the test queries.** Its bound comes from labelling the real query set, which is
  Endor's testing data.
- **The pool is smaller.** Upstream selects 100K out of 5M; ANNiE already uses the whole 80K
  pool, so selecting by difficulty could only drop rows, most of them easy.
- **One rule for every method.** No other method reweights its learning queries, and ANNiE's
  README asks for training queries "subject to the same distribution of the queries", which the
  learning pool is.

The cost: ANNiE sees fewer hard training queries than upstream's selected set, which may lower
its budgets on hard queries, most on the hard and very hard workloads.

### Sensitivity to query counts (proposed)

The counts above are defaults, not automatically tuned values. The following sensitivity study
is proposed; its sweeps have not been automated or formally evaluated across all methods and
datasets. It would vary the query counts while keeping every other setting at its default.

- **Learning curves.** Every method that uses learning queries would run with three or four learning
  counts around its default.

  | Method | Default | Learning counts swept |
  |---|---|---|
  | Ada-Ef | 200 | 200, 1K, 5K (its paper's own comparison) |
  | ConANN | 1K | 500, 1K, 5K, 20K |
  | Auncel | 5K | 500, 1K, 5K, 20K |
  | DARTH+ / DARTH+LB (HNSW, IVF) | 10K | 1K, 5K, 10K, 20K |
  | QBAT-IVF | 8K | 800, 2K, 8K, 20K |
  | ANNiE-simple / -quantile, LAET-IVF / -HNSW, LIRA, PCE-IVFPQ | 80K | 5K, 20K, 80K |

- **Tuning curves.** Every tuned method would run with 250, 500 and 1K tuning queries (the first
  rows of `tuning.1K.fvecs`).
- **Where.** Validation queries only, never testing, at k=100 and targets 0.9 and 0.99, on
  DEEP10M (L2) and MSMARCO8M (inner product); Ada-Ef on MSMARCO8M only. The proposed automatic
  learning-count selection below would also sweep the other datasets, at k=100 for every target.
- **Reading them.** A count is enough when its mean recall is within 0.005, and its mean
  distance computations within 10%, of the largest count's. The default results keep the
  default counts; the curves show what more data would change, and are reported as a result:
  how much data each method needs. For the capped methods (ANNiE, LAET, LIRA, PCE-IVFPQ) they show whether
  80K queries are past the point where the method levels off.
- **Upper bound of tuning.** For every method with a per-target setting, the setting is also
  chosen on the testing queries themselves. The gap to the normal result is the most that any
  amount of tuning of that setting could gain.
- **Reproduction checks.** For every method, one result of its paper, on a dataset the paper
  used and at the paper's settings, shows that the integration is faithful.
- **Same treatment.** Every method, DARTH+ included, goes through the same protocol and is
  reported at its defaults.

These comparisons are not part of the current automated workflow. The upper bound needs a switch
that runs the tuning search on testing queries. ANNiE's minimum leaf sizes (500 to 1,000, set for 100K queries) can give
constant models with few learning queries; the current code does not automatically scale them.

### Default and optimized settings

Only fixed per-method learning counts are implemented. The normal runner passes each value of
`LEARNING_QUERIES` in `experiments/endor.conf` directly to the method; it does not sweep or
automatically select counts. A custom config can override those values manually, as shown in the
[README](../README.md#changing-learning-query-counts). The quick-test and integration suite
deliberately use their own smaller counts. Alternate counts have not been formally tested across
all methods and datasets.

An automatic `SETTINGS=optimized` mode was proposed but is **not implemented**. Setting that
variable in a config has no effect; the runner continues to use `LEARNING_QUERIES`. The proposal was:

- **`default`.** The counts in [Queries per method](#queries-per-method), with no sweep.
- **`optimized`.** For every method, dataset and target, the learning sweep above would run at
  k=100 (every other setting at its default), and the count that does best on the validation
  queries is chosen. Best means the fewest mean distance computations among the counts whose
  mean validation recall meets the target or, if none meets it, the best mean recall. Counts
  within 0.005 recall and 10% distance computations of the best are treated as equal, and the
  smallest of them is taken. The count chosen at k=100 is then used for every k, and testing
  runs with it. Counts carry over between k values, never between datasets.

The proposed selection would use tuning queries for per-target settings and validation queries
for learning counts, then report testing results. No such automatic selection or mode is currently
available.

### Result files

```text
results/<Method>/<DATASET>/k<K>/<run name>.csv              one row per searched query
results/<Method>/<DATASET>/k<K>/<run name>_ids.csv          the IDs returned for each query
results/<Method>/<DATASET>/k<K>/<run name>_preparation.csv  one row per preparation step
results/<Method>/<DATASET>/k<K>/<run name>.json             command, options, split, provenance
results/sweeps/sweep-XXXXXX.txt                              machine, software, files and wall times of one launch
```

- **Run name.** `<run name>` holds the index parameters, the recall target, the query split
  and count, for example `M64_efC500_nlist2048_target0.95_testing-default_q1000`. Validation
  and testing runs of one setting get separate files. Every other setting (method settings,
  learning queries, source version) is in the JSON only, so a later run of the same setting
  into the same results folder replaces the files of the earlier one: give runs that must both
  be kept their own `RESULTS_DIR`.
- **Query file.** It has one row per evaluated query, and is the benchmark's only input for
  search quality and cost. `src/endor/` reads it for every method and aggregates the
  per-query values, so all methods are compared from the same per-query data.
- **Preparation file.** It lists every step the run depended on, each with its time: building
  or loading the index, then per-k and per-target preparation. A step shared by several runs,
  such as the index or a per-k model, appears in each of them and is marked as shared, so
  totals across runs do not count it twice.
- **Preparation columns.** The integrated runners write
  `step,k,target,seconds,reused,shared,artifact,memusage`.
  Deduplicate shared costs within a method by `(step, artifact)`; index builds can also be
  deduplicated across methods by index artifact. Imported indexes with no original build-time
  record have an empty `seconds` field for `index_build`; that cost is unknown, not zero.
  Their measured `index_load_validate` time is reported separately. New builds save their cost
  alongside the index. Common metric rescoring runs outside search latency.
- **`memusage` of a step** is its peak memory in MiB, measured as the query file's `memusage`
  (below), with one addition: while a step runs the index builder, that process's anonymous
  memory is added to the runner's. It counts what the runner already holds
  (the shared index, the evaluation query sets, earlier steps' results kept for search) as well
  as what the step itself allocates, so it is the memory needed to run that step. A reused step
  (`reused=1`) keeps its producer's value, as it keeps its time. `index_build` has an empty
  `memusage` for an index built before build memory was recorded (`<index>.build_memusage`).

#### Query file

Each row describes one evaluated query. The benchmark reads these files for every method and
computes all comparisons from them alone.

| Column | Meaning |
|---|---|
| `qid` | The query's 0-based row in the evaluation split's query file, as `ENDORDataLoader` returns it |
| `recall` | Recall@k: the fraction of the first k ground-truth ids that the result contains |
| `dists` | Distance computations made by the search (see below) |
| `rde` | Relative distance error of the result |
| `dr` | Total distance ratio of the result |
| `latency_ms` | Mean wall-clock time of the method's answer to this query across `NUM_EXPERIMENTS` passes, in milliseconds, timed on the thread that searched it while `SEARCH_THREADS` searches ran at once (see [Rules](#rules)) |
| `qps` | Queries per second over the whole query set: its queries times `NUM_EXPERIMENTS`, over the wall-clock time of those passes. The same on every row |
| `memusage` | Peak memory of the runner process while it searched this query set, in MiB (see below). The same on every row |

After these common columns, each method adds its own: first its per-query values (for example
ANNiE's predicted budget or LIRA's `lists_scanned`), then its chosen setting, the same on every
row (for example REM's `ef_search` and `tuning_recall`). The benchmark ignores them.

- **`memusage`** is the memory a method holds to answer queries. `evaluate()` (in
  `src/endor/endor_runner.hpp`) first returns freed memory to the system (`malloc_trim`), then
  samples the process's anonymous resident memory every 10 ms while the passes run, and at their
  start and end, and reports the largest value. Anonymous memory is what the process allocated
  itself: the index it searches, the method's own structures (models, tables, LIRA's
  partitions, Quake's lists) and every search thread's state (for example hnswlib's visited
  arrays). The memory-mapped base vectors, which only scoring reads, are file-backed and do not
  count.
  - **Only what search needs.** Before evaluating, every runner releases what only preparation
    needs: the learning queries (loaded for each k's fitting only), traces, score tables and
    training rows. The tuning queries (at most 1,000) and the evaluation query sets stay loaded,
    a few MB that every method holds alike, and every query set keeps only its first `max(k)`
    true neighbours in memory.
  - **Comparing methods.** The shared index is part of it, the same for every method on that
    index (hnswlib HNSW, Faiss HNSW or IVF), so a method's own cost is its difference from the
    plain search on the same index (REM-HNSW, PiP's disabled patience on hnswlib, or REM-IVF).
    Per-thread state grows with `SEARCH_THREADS`.

- **`qid` is universal.** It is the query's row in the split's file. Every method reads the
  same rows through `ENDORDataLoader`, in file order: the first `--validation_queries` validation
  queries, and the fixed sample of `--testing_queries` testing queries (see
  [Datasets](#datasets)). So a `qid` names the same query vector in every method's file, and
  the benchmark can join files on (dataset, split, `qid`).
- **`recall` is id-based.** A returned id counts only if it is among the first k ids of the
  ground truth. When several base vectors are equally far from the query, a correct neighbour
  with a different id counts as a miss, so even an exact result can score below 1. That is
  accepted, because it is how recall is defined. `rde` and `dr`, which compare distances rather
  than ids, measure the quality of such results.
- **`dists`** counts every distance the search computes between the query and a vector of the
  index:
  - for HNSW, the upper-layer descent and the base-layer search;
  - for IVF, the coarse quantizer's centroid distances (`nlist` of them with a flat quantizer)
    plus the vectors scanned in the probed lists.

  Every integrated IVF runner includes coarse distances. LIRA includes all
  centroid comparisons and counts each comparison in its redundant partitions.
- **`rde` and `dr`** follow Patella and Ciaccia, "The Many Facets of Approximate Similarity
  Search", SISAP 2008 (Table 3, "Performance measures for approximate similarity search"). Let `r_1..r_k` be the
  returned neighbours and `g_1..g_k` the true ones, each ordered by distance to the query `q`:

  ```text
  rde = (1/k) * sum_i ( d(q, r_i) / d(q, g_i) - 1 )     0 for an exact result, unbounded above
  dr  = sum_i d(q, g_i) / sum_i d(q, r_i)               in (0, 1], 1 for an exact result
  ```

  Edge cases:
  - **Zero distances.** When some `d(q, g_i)` is 0 (the query equals a base vector, as 15 of
    GIST1M's testing queries do), `rde` would divide by zero. Every zero distance, true or
    returned, counts as `1e-10` instead (`kZeroDistance` in `src/endor/endor.hpp`), far below
    any distance between two distinct vectors: a returned copy has no error, and a missed one
    an error of about `d(q, r_i) / 1e-10`, very large but finite.
  - **Zero returned distances.** If both sums in `dr` are 0, every returned neighbour is at
    distance 0, so the result is exact and `dr` is 1.
  - **Short results.** Some searches return fewer than k distinct results, for example
    hnswlib with efSearch below k, IVF with few probed lists, or ConANN's and LIRA's empty
    answers (see the README's
    [method behaviour](../README.md#method-behaviour-to-know-when-reading-results)). A missing
    result counts as a miss for `recall`. For `rde` and `dr` it counts as a neighbour at
    `|q| + M`, the farthest any base vector can be from the query (`M` the largest base norm):
    on L2, `d(q, x) <= |q| + |x| <= |q| + M`, and on inner product the lifted distance below is
    the Euclidean distance between `(q, 0)` and a vector of norm `M`. So both stay finite, no
    query is dropped from a mean, and returning any vector in a missing result's place never
    scores worse. (Until November 2026 a short result scored `rde = inf` and `dr = 0`, which
    made the mean RDE of any result file with one short answer infinite.)
- **The distance `d`.** Both measures need a true distance:
  - **L2 datasets.** `d` is the Euclidean distance, not its square, which libraries usually
    return.
  - **Inner-product datasets.** Inner product is a similarity, and it can be negative (GLOVE1M
    is not normalised). Here `d` is the distance of the standard reduction from maximum inner
    product to nearest neighbour: `d(q, x) = sqrt(|q|^2 + M^2 - 2 <q, x>)`, where `M` is the
    largest norm among the base vectors. It orders neighbours exactly as the inner product does,
    and it is a Euclidean distance in the augmented space. On unit-norm data such as MSMARCO8M
    it equals the Euclidean distance between the vectors.
- **The measures are computed in one place: `src/endor/endor.hpp`.** Runners do not implement
  `recall`, `rde` or `dr`. They pass each query's returned ids to the measure functions in
  `endor.hpp`. These functions recompute every distance, on both sides, from the base vectors
  (memory-mapped from the dataset file) and the ground-truth ids. The values then do not
  depend on how a library reports distances (squared L2, `1 - <q, x>`, quantised codes), and
  every method uses the same definitions.

### Compared methods

Each entry below is one method in the comparison, with its own name, results directory
(`results/<name>/`) and runner. Variants of one code base share its `src/` directory.

| Method | Code | Notes |
|---|---|---|
| Ada-Ef | `src/methods/Ada-Ef/` | |
| Ada-Ef-faiss | `src/methods/Ada-Ef-faiss/` | Ada-Ef inside Faiss's HNSW search, shared Faiss HNSW graph; not in the default `METHODS` |
| ANNiE-simple | `src/methods/ANNiE/` | L1 model, which predicts the median budget |
| ANNiE-quantile | `src/methods/ANNiE/` | Quantile model, with the quantile level as a parameter |
| ANNiE-simple-faiss, ANNiE-quantile-faiss | `src/methods/ANNiE-faiss/` | ANNiE's traversal on the shared Faiss HNSW graph; not in the default `METHODS` |
| Auncel | `src/methods/Auncel/` | Endor adapter of its geometric stopping model |
| ConANN | `src/methods/ConANN/` | |
| LAET-HNSW | `src/methods/LAET/` | Faiss HNSW |
| LAET-IVF | `src/methods/LAET/` | Faiss IVF |
| LIRA | `src/methods/LIRA/` | |
| PCE-IVFPQ | `src/methods/PCE-IVFPQ/` | PCE-Net on the shared IVF-Flat, the paper's PCE-IVF-Flat configuration |
| QBAT-IVF | `src/methods/QBAT/` | QBAT (ML) in consistency mode, implemented from the paper (no public code) |
| PatienceEE-IVF | `src/methods/PatienceEE/` | Rule-based patience only, without the LightGBM exit model; its faiss 1.7.4 fork, shared IVF |
| PiP | `src/methods/PiP/` | |
| PiP-faiss | `src/methods/PiP-faiss/` | PiP inside Faiss's HNSW search, shared Faiss HNSW graph; not in the default `METHODS` |
| Quake | `src/methods/Quake/` | Its own adaptive scanning only, never its SPANN mode |
| REM-HNSW | `src/methods/REM/` | Tuning baseline, Faiss HNSW |
| REM-IVF | `src/methods/REM/` | Tuning baseline, Faiss IVF |
| DARTH+-HNSW, DARTH+LB-HNSW | `src/methods/DARTH/` | DARTH's Faiss fork, shared Faiss HNSW graph |
| DARTH+-IVF, DARTH+LB-IVF | `src/methods/DARTH/` | DARTH's Faiss fork, shared IVF |
| SPANN-IVF | `src/methods/SPANN/` | SPANN's query-aware pruning, ported from SPTAG, on the shared IVF; SPANN's own index is not used |

**Each runner uses its method's own algorithm.** LAET, Auncel and SPANN-IVF have Endor-specific
ports of their stopping logic on the shared Faiss tree in `src/commons/faiss`. Their originals
(faiss 1.5.2 forks for LAET and Auncel, SPTAG for SPANN) are not vendored;
`docs/method_repo_changes/LAET.upstream.json`, `Auncel.upstream.json` and `SPANN.upstream.json`
record the repository, commit and the files ported. These
adaptations are described in the method READMEs.

**Faiss-graph variants of the hnswlib methods.** Ada-Ef, ANNiE and PiP run on the hnswlib graph,
and REM-HNSW, LAET-HNSW and DARTH+ on the Faiss one, so a gap between them mixes the method with
the backend. Ada-Ef-faiss, ANNiE-simple-faiss, ANNiE-quantile-faiss and PiP-faiss are Endor ports
of those three methods onto the shared Faiss HNSW graph, so each can be compared with itself on
both backends. They are separate methods, each in its own folder (`src/methods/PiP-faiss/`,
`Ada-Ef-faiss/`, `ANNiE-faiss/`), with their own results, not in the default `METHODS`. They
reuse their original method's code from its folder, which they do not change.

- **PiP-faiss and Ada-Ef-faiss run inside Faiss's own HNSW search.**
  `src/endor/endor_faiss_hnsw_search.hpp` reproduces `faiss::HNSW::search` (bounded queue,
  default method) step by step, with Faiss's descent, candidate heap, top-k heap, visited table
  and distance kernels, and with hooks. PiP's rule runs after each expansion; Ada-Ef's
  statistics phase lifts Faiss's stopping rule, then resizes the candidate heap to the chosen
  efSearch. Ada-Ef-faiss fits its table with Faiss searches and writes it in Ada-Ef's format.
  With PiP's patience disabled, the search is Faiss's own: the same IDs and REM-HNSW's distance
  count.
- **ANNiE-faiss is ANNiE's traversal on Faiss's graph.** ANNiE's search is its own best-first
  walk with no efSearch bound, so there is no Faiss loop to run it in: its labels, features,
  clustering coefficients, turning point and two-phase search run on Faiss's base-layer lists
  with Faiss's descent, distance computer and visited table
  (`src/methods/ANNiE-faiss/endor_annie_faiss.hpp`).
- **What a comparison isolates.** PiP against PiP-faiss (and the same for Ada-Ef and ANNiE)
  differs in graph and search code; PiP-faiss with patience disabled against REM-HNSW differs
  in nothing; PiP's patience disabled against REM-HNSW is the two backends' plain searches.
  The two graphs can also differ in reach: on the synthetic inner-product fixture, Faiss's base
  layer reaches 2,741 of 3,000 nodes from its entry.

A competitor implemented inside another method's
code base is never run; the competitor's own entry runs instead. Examples: Quake's SPANN mode
(SPANN's pruning runs from `src/methods/SPANN/`, as SPANN-IVF), and the Auncel paper's Faiss baseline. PiP
comes from Ada-Ef's repository, but it was extracted into `src/methods/PiP/` as a method of its own,
and that is where it runs.

### Common options

Every runner spells these options the same way, so the experiment scripts can drive all
methods alike. The scripts take the values from `experiments/endor.conf` (see
[Benchmark configuration](../README.md#benchmark-configuration)). The runners use
`src/endor/endor_runner.hpp` for option parsing, query loading, fresh preparation and result files.

| Option | Meaning |
|---|---|
| `--data_dir`, `--dataset` | Dataset root, and the `ENDORDataLoader` dataset name (`GIST1M`, ...); its metric comes from ENDORDataLoader's table |
| `--testing_workloads` | Space-separated testing workloads; defaults to `default easy medium hard veryhard`; preparation and validation use default files |
| `--num_experiments` | Number of complete query passes to average for latency (`NUM_EXPERIMENTS=3`) |
| `--k "LIST"` | Neighbours per query; the index is loaded once and each k is prepared and searched in turn |
| `--target_recalls "LIST"` | Recall targets in (0, 1], evaluated |
| `--tuning_target_recalls "LIST"` | Recall targets in (0, 1] that the methods with a per-target setting prepare, with `--target_recalls` added (see [Tuning](#tuning)) |
| `--learning_queries`, `--tuning_queries` | How many queries of each preparation split to use (the first N); `run_endor.sh` passes each method's own learning count, which may be 0 |
| `--validation_queries`, `--testing_queries` | How many queries to search; 0 validation queries skips validation |
| `--M`, `--ef_construction`, `--ef_search` | Shared HNSW parameters and the largest efSearch a search may use |
| `--nlist`, `--nprobe` | Shared IVF parameters and the largest nprobe a search may use (Quake's APS candidates too) |
| `--index_dir` | Index cache (`index/` in the config) |
| `--work_dir` | Preparation artifacts: models, score and tuning tables |
| `--results_dir` | Results root; the runner appends `<Method>/<DATASET>/k<K>` |
| `--build_threads` | Threads for preparation (`BUILD_JOBS`) |
| `--index_threads` | Threads that build a missing shared index (`INDEX_THREADS`) |
| `--search_threads` | Queries searched at a time by evaluation and tuning, each on one thread (`SEARCH_THREADS`) |
| `--setting NAME=value` | One of the method settings in `METHOD_SETTINGS`, repeated for each; a runner reads those of its method by name |

Every runner takes every option, so one list, `experiments/runner_options.sh`, serves them all; a method ignores
the settings it does not use.

### Checks

The shared integration suite (`scripts/tests/run_endor_integration.sh`) runs the methods on synthetic
inner-product and L2 datasets, independently rescores their results, checks preparation and
tuning records, and verifies search ceilings for ten variants. The GLOVE10K quick-test
provides an additional end-to-end run on a small real dataset.

### Rules

- Models are fit on the `learning` split and settings are tuned on the `tuning` split.
  Validation and testing queries are only searched.
- Methods evaluate a fixed sample of up to 1,000 eligible queries of each available testing
  workload, and the first 1,000 eligible validation queries.
- A query's latency covers exactly the method's answer to it: `evaluate()` times the method's
  search callback, which runs the search, including any per-query feature extraction or
  model inference, and returns the IDs, distance count and per-query values. Scoring, file
  writing and everything else are outside the timer; preparation is reported in the
  preparation file. Complete query passes repeat `NUM_EXPERIMENTS` times (default 3), without
  warmups. One CSV records mean latency per query; IDs, measures and counters are from the
  first pass. Preparation runs once, and scoring/output happen after the repeated searches.
- Each pass searches `SEARCH_THREADS` queries at a time, each on one thread, so a query's
  latency is measured while the others run: it includes their load on memory bandwidth and
  caches, which slows scan-heavy IVF searches more than graph searches. Results with different
  `SEARCH_THREADS` (recorded as `search_threads` in each result's JSON) are not comparable in
  latency; recall, IDs and distance counts do not depend on it. `SEARCH_THREADS=1` measures
  one query at a time, as on an idle machine.
- Every runner and index build runs under `NUMA_POLICY` (`experiments/endor.conf`;
  `numactl --interleave=all` by default), so that its memory is spread evenly over the
  machine's NUMA nodes whatever thread first touched it, and Linux does not move it later.
  The shared indexes are read by one thread, and 128 concurrent IVF scans are limited by memory
  bandwidth: without a policy, the cluster runs before 2026-12-27 searched at speeds up to 2x
  apart in different processes on the same node and data. Each sweep's record lists the policy.
- `experiments/run_endor.sh` stays thin: it builds the runners and calls them with a dataset
  and parameters. Method logic lives in the runner and the method's code, never in the scripts.
- Build all Endor runners with `experiments/build_endor.sh`. Method READMEs
  distinguish this path from standalone vendored build instructions.

## Inner-product adaptations

Deviations from upstream on inner-product datasets (GLOVE1M, the T2I datasets and MSMARCO8M). The Quake
finding is GLOVE1M's.

- **Quake:** retain raw IP ranking and the original IVF. For spherical APS only, use the
  equivalent lift `x'=(x/M, sqrt(1-|x|²/M²))`, `q'=(q/|q|,0)`: normalize the k-th score
  by `M*|q|`, use normalized-query bisector angles, and dimension `d+1`. Zero queries
  scan every candidate list. APS remains a geometric estimate, with no new
  recall guarantee implied by the lift.

  **Finding:** on GLOVE1M, with all 1024 lists as candidates (as now), the lift leaves APS
  without a usable stopping signal. Base norms
  vary widely (median 5.5, maximum 18.7), so the lifted k-NN cap is 80–83° wide and crosses
  every list boundary. Upstream's cap formula then returns 1.0 ("cap entirely in c_j") for
  69–88% of the boundaries, although at most half of a cap can lie beyond a bisector its
  centre is not on. The recall estimate collapses to the share of the data scanned: at
  k=100 and target 0.8, Quake reaches recall 0.957 by scanning 72% of the base vectors,
  where the fewest lists in the same order reach 0.8 with 37%. Its searches and distance
  counts are correct; only its stopping overshoots. The spherical/IP cap formula remains
  unchanged; the L2 cap correction does not address this branch.
- **ConANN:** select the minimum heap score for IP's k-th neighbor. Normalize its lifted
  squared distance by `(|q|+M)²` in both preparation and search. Keep list-rank penalties
  and floating-point regularization identical in tuning and search, including ties. A monotone threshold search keeps the feasible endpoint of
  the finite-sample risk bound; an unattainable corrected bound requests a full configured
  scan and is explicitly flagged. The crossing list is counted even though the previous
  prefix supplies the returned neighbors.
- **Ada-Ef:** estimate the distribution of `1-q.x`, matching hnswlib's distance ordering.
  The upstream `CosineDistanceEstimator` computes these moments without normalizing data;
  its full covariance is valid here despite the class name. Upstream builds it from a copy of the
  whole base (n x d floats); both runners compute the same moments from the mapped base, 64 rows
  at a time, with upstream's threads and order of summation (`endor_ada_ef_moments.hpp`), so
  `distribution.bin` is bit-identical without that copy (since 2026-12-20). Table fitting keeps zero-recall
  queries and handles flat recall slopes without division by zero or premature stopping.
- **ANNiE:** descend the shared graph's upper layers in preparation and search, and count
  that work in labels, turning-point features and online budgets. Use lifted squared
  distances for nonnegative feature ratios while preserving raw-IP neighbor ordering.
  Labels count the current result heap's ground-truth IDs, including the entry point and
  evictions, and are checked by replaying the corresponding online budgets. All labels,
  coefficients and models are recomputed for this graph. Its feature bitset holds neighbour
  sets up to k = 1024, so k = 250 and k = 500 fit. L1 and quantile regression predict budgets;
  neither is automatically a per-query recall guarantee.
- **REM:** separate `IndexHNSWFlat` and `IndexIVFFlat` searches in the same Faiss library.
  Map each k/target to a fixed effort on tuning-default queries only. Respect the configured
  efSearch/nprobe ceiling and report `target_reachable=0` if the learning mean cannot
  reach the target there. HNSW counts include the initial entry-point distance and all
  subsequent graph distances; IVF counts include all coarse-centroid distances.
  See [REM implementation details](../src/methods/REM/README.md).
- **PatienceEE-IVF:** searches the shared inner-product IVF with its fork's raw-IP
  search, as REM does. Its patience rule compares top-k IDs only, so it needs no distance scale.
- **SPANN-IVF:** a ratio of inner products bounds nothing (they can be negative), so its rule
  compares lifted squared distances, `|q|^2 + M^2 - 2 q.c`: the squared L2 distance between
  `q' = (q, 0)` and `c' = (c, sqrt(M^2 - |c|^2))`, M^2 the largest squared norm of a base vector
  or centroid. It orders the centroids as the coarse search's inner product does and is
  nonnegative. The shared IVF's inner-product centroids have norm 1, so the ratios lie close to 1
  and the grid includes small epsilons. Like Quake's lift, it implies no recall guarantee.
- **QBAT-IVF:** its features use the lifted distance `sqrt(|q|^2 + M^2 - 2 q.c)`, as PCE-IVFPQ's
  do, which ranks the centroids as the coarse search's inner product does. Its budgets come from
  the inner-product ground truth.

## L2 adaptations

On L2 datasets (DEEP10M, DEEP50M, DEEP100M, GIST1M and UCASELAW7M), the shared indexes and the
searches of every method but Ada-Ef use squared L2 distances, the metric most methods were written
for, so no lift is needed:

- **Shared indexes.** The index builder builds each dataset's indexes by its metric: the IVF by
  plain k-means (spherical k-means on inner product), and both HNSW graphs with L2 distances.
  Their file names end in `_l2` (`_ip` on inner product).
- **Quake:** native APS candidate selection and L2 search, with the cap-volume correction
  recorded below. This estimator remains approximate; targets are not calibrated.
- **REM, DARTH+, LIRA and PatienceEE:** their own searches support both metrics, unchanged.
- **SPANN-IVF:** its rule on the coarse search's squared L2 distances, as SPTAG compares them.
- **ConANN:** its fork's L2 score, the k-th squared distance over `MAX_DISTANCE`. That scale is
  estimated from the data as upstream's evaluator does for a prebuilt index
  (`estimate_max_distance_from_file`): twice the largest squared distance from one random base
  vector to 5,000 others.
- **Ada-Ef:** not run. It is designed for inner product: it models the distance distribution for
  cosine and inner product only. So it runs on the inner-product datasets (GLOVE1M,
  T2I10M, T2I50M, T2I100M, MSMARCO8M); on an L2 dataset its runner prints that it skips it and writes nothing.
- **ANNiE and PiP:** hnswlib's L2 space; ANNiE's features are its squared distances, as upstream.
- **LAET, Auncel, PCE-IVFPQ and QBAT-IVF:** their features use the squared L2 distances
  (PCE-IVFPQ's and QBAT-IVF's the Euclidean ones, as their papers'). Auncel's list boundaries are the bisectors between
  centroids, as in Auncel: the query's distance to one is `(d_j - d_0) / (2 |c_0 - c_j|)`, from
  its squared distances `d` to the two centroids.

The integration suite runs every method but Ada-Ef on an L2 fixture (DEEP10M) as well as on
GLOVE1M's, and checks that Ada-Ef writes nothing there.

With 1,000 learning queries, ANNiE's upstream minimum-leaf settings can produce constant
models (see [Sensitivity to query counts](#sensitivity-to-query-counts)).
A successful process is not evidence that every query meets its target. ConANN's two score tables (1K learning and 1K tuning
queries) take about 6 GB across the default k values.
Their preparation runs up to `BUILD_JOBS` independent single-query scans concurrently,
with one temporary trace per worker and ordered writes after each batch. It prints
query-count progress after batches roughly every 30 seconds. Each query still scans
the full configured candidate universe; this changes preparation throughput, not
the scoring, calibration or stopping rule. `BUILD_JOBS=1` retains serial execution.

## Open questions

- **Full-data model quality.** LAET's Endor adapters support raw IP, L2 and both index
  families. PiP, LIRA, LAET and Auncel now have explicit tuning grids. Their
  held-out target shortfalls and preparation capacity still need assessment on
  the complete GLOVE1M splits.
- **Metadata.** The integrated runners write a JSON file next to each result with the
  command, resolved options, source fingerprint and machine. The remaining methods need
  the same interface when they are integrated.
- **Remaining reporting work.** The twenty runners emit command/configuration, source/index/data
  identities and target/k JSON metadata. Machine details and resolved options are included, and
  the JSON names its `run_endor.sh` launch (`sweep`), whose record in `results/sweeps/` lists the
  commit, CPU, compiler, libraries, Python packages, data and index files and each runner's
  whole-process wall time. Learned models are not hashed (keep the run workspace), and the
  record documents CPU affinity and frequency but does not set them. A complete benchmark
  aggregation tool is still needed before publication.

## Local changes to upstream code

Each method's upstream repository and commit are recorded in
`docs/method_repo_changes/<Method>.upstream.json` (the shared Faiss in `commons-faiss.upstream.json`),
so everything removed below is recoverable from it.

- Git metadata (`.git`, `.github`, CI configs) removed from every method.
- Quake's L2 cap volume uses `I_x((d+1)/2, 1/2)` with
  `x = 1 - (boundary_distance / radius)^2`; the pinned upstream implementation incorrectly
  takes an extra square root of x. The adapter gives APS the `IVF_NPROBE` nearest lists as
  candidates, every IVF method's ceiling, instead of the native `initial_search_fraction=0.1`
  of nlist. Shared IVF partitions and the documented IP lift remain benchmark adaptations.
- GPU support removed from every method (CUDA/RAFT/ROCm/cuVS build options, GPU
  sources, GPU-only scripts and tests). LIRA and PatienceEE's encoders run on CPU.
- Searches run `SEARCH_THREADS` queries at a time, so Faiss's distance counters (`hnsw_stats`,
  `indexIVF_stats`) are `thread_local` instead of process-wide in the shared Faiss
  (`src/commons/faiss`), ConANN's fork and DARTH's fork: each query reads its own count. LAET's
  ported HNSW engine (`endor_laet_common.hpp`) keeps one visited array per search thread.
  Quake's `common.h` switches OpenMP parallel regions off at program start
  (`omp_set_max_active_levels(0)`, for its own worker threads); its Endor runner allows one
  level again and fills APS's lazily built L2 lookup table before searching. PatienceEE's fork
  needs no change: its runner gives every search its own statistics and early-exit buffers
  (`search_preassigned*`), so the fork's process-wide `indexIVF_stats` is never written, and so
  does SPANN-IVF with the shared Faiss. No search logic
  changes; a parallel run returns the same IDs and distance counts as a sequential one.
- Ada-Ef's `benchmarking-darth/` removed; DARTH and LAET are separate methods (`src/methods/DARTH/`,
  `src/methods/LAET/`).
- DARTH's fork: the DARTH+ predictors (`impl/DeclarativeRecall.h`) free their LightGBM models,
  which they used to leak (one set per search thread and target), and cannot be copied. Search
  results are unchanged; the leak inflated DARTH+'s `memusage` from target to target. The
  other changes to DARTH's code are in its [README](../src/methods/DARTH/README.md).
- ANNiE's trainer (`endor_annie_train.hpp`, Endor's port of `annie-train.py`) drops capped labels as
  upstream does; when at most one label is uncapped it trains on every row instead of failing,
  so budgets go to the label cap. Runs with two or more uncapped labels are unchanged.
- ANNiE's and LAET's trainers run in C++ in the runner, with LightGBM's C API, instead of in
  Python (`annie_train_e2e.py` and LAET's `endor_train.py`, removed on 2026-11-16; see
  [Preparation](#preparation)). They keep the scripts' parameters, row order, label transforms,
  scikit-learn's validation split (ANNiE) and LightGBM's early stopping (ANNiE). ANNiE now
  trains on its features' float values, where the script read them back from a CSV with 9
  significant digits; LAET's features and labels are the same doubles as before.
- PCE-Net's trainer runs in C++ in the runner, on libtorch, instead of in Python
  (`endor_train.py`, removed on 2026-11-16; see [Preparation](#preparation)). It writes the same
  model files as the script did. The authors' Python code (`OurModel/`), which no longer ran, was
  removed then too (it is at commit 34166b39).
- LIRA's partitions and probing model are built in C++ in the runner (`endor_lira_train.hpp`)
  instead of in Python (`lira_e2e.py`, removed on 2026-11-16; see [Preparation](#preparation)).
  Given the same k-means, the model files are the script's; the k-means runs on the shared Faiss
  1.15 instead of faiss-cpu 1.9.0, which can move points that are equally near two centroids on
  large samples. Upstream's `model_probing.py` and `utils.py`, which no longer ran, were removed
  then too (they are at commit 34166b39).
- Scripts and notebooks unrelated to running the methods removed. All are recoverable from
  each method's upstream commit:
  - upstream experiment launchers, plots and motivation experiments (ANNiE's `script/`, ConANN's
    `experiments/plots/`, `experiments/rag-motivation/` and `generate-skew.ipynb`, Quake's
    `scripts/`, `examples/` and `test/experiments/`, Ada-Ef's `data_prep.ipynb`);
  - Ada-Ef's copy of hnswlib's Python bindings and packaging, which do not expose Ada-Ef
    (`python_bindings/`, `setup.py`, `pyproject.toml`, `MANIFEST.in`, `Makefile`, Python tests
    and examples);
  - in Quake's bundled faiss, pybind11 and concurrentqueue:
    Python benchmarks, demos, tutorials and tests, conda recipes, and, in Quake's faiss (built
    without Python), the Python bindings and `contrib/`.
- Files that no benchmark build compiles and no runner runs removed (verified against the
  builds' compiler dependency files and the directories CMake configures):
  - Ada-Ef's `examples/`, experiment driver (`experiments_driver/`) and `setup.sh`;
  - ANNiE's upstream programs (`src/*.cpp`), its Python scripts and `src/hnswlib/vamana.h`.
    `src/annie_e2e.h` and `endor_annie_train.hpp` port the parts the runners need;
  - LIRA's `LIRA_largescale.py`, which `endor_lira_train.hpp` and `src/lira.h` port, and `LIRA_smallscale.py`;
    on 2026-11-16 also `model_probing.py` and `utils.py`, which `endor_lira_train.hpp` ports;
  - PCE-IVFPQ's `OurModel/`, the authors' Python code, on 2026-11-16: `endor_pce_train.hpp`
    and `endor_pce.hpp` port the parts the runner needs (in this repository at commit 34166b39);
  - Quake's Python package and bindings (`src/python/`, `src/cpp/bindings/`,
    `third_party/pybind11/`, `setup.py`) and the two upstream CMake files that only they used
    (`quake/CMakeLists.txt`, `third_party/CMakeLists.txt`);
  - ConANN's Faiss Python bindings (`conann/faiss/python/`, built only with
    `FAISS_ENABLE_PYTHON`, which the build turns off) and `conann/contrib/`;
  - PatienceEE's `c_api/`, `faiss/python/`, `contrib/`, `conda/`, `misc/`, `demos/`, `benchs/`,
    `tutorial/` and the authors' `early_exit/` experiment code (its top-level `CMakeLists.txt` no
    longer configures `demos`, `benchs` and `tutorial/cpp`; Python, the C API and the tests are
    turned off);
  - SPTAG (SPANN's code), entirely, when SPANN was replaced by SPANN-IVF, a port of its pruning
    rule: `src/methods/SPANN/` keeps the port, SPTAG's `LICENSE` and a README, and the tree as
    integrated (trimmed, with in-memory postings) is in commit `2b7bf751`;
  - non-code files: READMEs inside the vendored trees, Quake's Sphinx docs, Dockerfile and
    packaging files, LIRA's figures and `requirements.txt`, hnswlib's `ALGO_PARAMS.md` and
    `TESTING_RECALL.md` in Ada-Ef, PatienceEE's `EARLYEXIT.md`, `CHANGELOG.md`, `INSTALL.md`,
    `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `Doxyfile`, `.clang-format`, `.dockerignore` and
    `faiss/.flake8`, and the upstream `.gitignore` files.

  Every file a benchmark build compiles or configures stays, so every build configures as
  before. Each method keeps its licence and its DR-Bench README.
- Upstream's own tests and benchmarks removed from the integrated methods and the shared Faiss,
  since this repository runs them rather than developing them: Ada-Ef's `tests/`, Quake's `test/`,
  `tests/` in Quake's bundled faiss and concurrentqueue, concurrentqueue's `benchmarks/`, ANNiE's
  `src/test_prediction_moment.cpp`, PatienceEE's `tests/`, and `tests/` and
  `perf_tests/` in `src/commons/faiss`. No
  benchmark build uses them (Quake's CMakeLists and `src/endor/endor_faiss_options.cmake` turn
  `BUILD_TESTING` off), and they are recoverable from each upstream commit. The benchmark's own
  tests are all in `scripts/tests/`.
- `src/methods/PatienceEE/faiss/IndexIVF.cpp`, the patience rule
  (`search_preassigned_with_early_stopping`): the first list is no longer stable (upstream gave
  it an overlap of k with no previous top-k to compare, so patience 1 always stopped after one
  list), and a list after which the top-k is incomplete is not stable either (upstream counted its
  `-1` padding as unchanged neighbours, so a search could stop with fewer than k results).
- `src/methods/PatienceEE/faiss/impl/HNSW.cpp`: namespace-scope lambda changed from `[&]` to
  `[]` so the file compiles. (Its HNSW early exit, which the benchmark does not use, compares the
  top-k against an uninitialized `previous_I` buffer, so those searches are nondeterministic; left
  as upstream.)
- PatienceEE's top-level `CMakeLists.txt` adds the PatienceEE-IVF runner and the check, sets the runners'
  compile flags, links OpenMP (the search threads, as for every runner), turns off Python, the
  C API and upstream's tests, no longer
  configures the removed `demos`, `benchs` and `tutorial/cpp`, finds
  LightGBM's headers and library (the fork's `IndexIVF.h` includes LightGBM's C++ headers; they
  are a system include of the runners, searched after the fork's own, so a prefix that also
  holds a faiss installation cannot shadow the fork's headers) and defines `MM_MALLOC=1`, as
  LightGBM's own x86 build does. The runner uses only the rule-only IVF early exit (see
  [src/methods/PatienceEE/README.md](../src/methods/PatienceEE/README.md)).
- SPANN-IVF (`src/methods/SPANN/endor_spann_ivf.hpp`) ports SPTAG's query-aware pruning
  (`SPANN::Index::SearchIndex` in `AnnService/src/Core/SPANN/SPANNIndex.cpp`) onto the shared
  IVF: the heads are its centroids, ranked exactly, the postings its lists and the cap
  `IVF_NPROBE`. Its epsilon bounds the Euclidean distance (`(1 + epsilon)^2` on SPTAG's squared
  distances; the paper's experiments put `1 + epsilon` on the squared distance), inner product
  is compared through a lift (see [Inner-product adaptations](#inner-product-adaptations)), and
  SPTAG's guard against pruning applies only at a limit of 0, where upstream uses 0.1, a
  threshold for its integer example vectors that on float data is an ordinary distance. See
  [src/methods/SPANN/README.md](../src/methods/SPANN/README.md).
- ANNiE runs as one online search in its Endor runner (`src/annie_e2e.h`: feature
  extraction and inference inside the search, with the L1 or a quantile model; see
  [src/methods/ANNiE/README.md](../src/methods/ANNiE/README.md)). The feature search used for training now
  records `dist_start`, which upstream left at 0, so three features were constant.
- LIRA runs the offline steps of `LIRA_largescale.py` before the search, in C++
  (`endor_lira_train.hpp`; in Python, `lira_e2e.py`, until 2026-11-16), and each query online in
  C++ (`src/lira.h`), where upstream only evaluates retrospectively. Its probing
  MLP trains on the learning queries, labelled from their ground truth, instead of on the base
  sample (see [src/methods/LIRA/README.md](../src/methods/LIRA/README.md)).
- REM (`src/methods/REM/`): REM-HNSW uses native Faiss `IndexHNSWFlat` alongside
  REM-IVF's `IndexIVFFlat`, with the shared stock Faiss (`src/commons/faiss`) and shared
  bounded tuning code. See [src/methods/REM/README.md](../src/methods/REM/README.md).
- PiP (`src/methods/PiP/`, from Ada-Ef's repository): only PiP is kept. That is stock hnswlib v0.8.0 plus
  PiP's two search functions, with distance counters and a level-generator lock. Upstream's
  Eigen/Boost/HDF5 experiment driver is removed; the Endor runner replaces it
  (see [src/methods/PiP/README.md](../src/methods/PiP/README.md)).
- LAET and Auncel are ports, not vendored copies: `endor_laet_common.hpp` ports LAET's
  stopping rules from `faiss-learned-termination`, and `endor_auncel_model.hpp` ports Auncel's
  model from its faiss 1.5.2 fork, both onto the shared Faiss tree. Their files in
  `docs/method_repo_changes/` name the upstream files each port comes from. Auncel's search keeps
  max(k, `AUNCEL_MAX_TOPK` = 100) candidates, as upstream keeps its ground truth's 100 whatever k
  is requested: its saturation stop watches the worst of them, its recall estimate and answer use
  the best k, and its curves are fit on them (since 2026-11-16; before, the port kept k in both, so
  a top-10 search watched its 10th candidate and its curves had 2 observations per query, not 25). See [src/methods/LAET/README.md](../src/methods/LAET/README.md)
  and [src/methods/Auncel/README.md](../src/methods/Auncel/README.md).
- ConANN: the authors' faiss 1.9.0 baseline (`faiss-1.9.0/`) and its experiment controller
  were removed; the Endor runner builds only ConANN's own fork in `conann/`.
- QBAT-IVF has no upstream code: its authors did not publish it, so `endor_qbat.hpp` implements
  QBAT (ML) in consistency mode from the [paper](https://research.google/pubs/qbat-model-based-query-budget-autotuner-for-clustering-based-approximate-nearest-neighbor-search/). See
  [src/methods/QBAT/README.md](../src/methods/QBAT/README.md) for what it follows and where it
  differs.
- PCE-IVFPQ comes from a partial archive of the authors' code (`HD-Learned_Index_part1of2`);
  its second part was never provided. Endor kept the PCE parts unchanged in `OurModel/` until
  2026-11-16, when the C++ ports left them unused and they were removed (commit 34166b39 has
  them); another method in the archive and the LightGBM competitor were removed earlier
  (`docs/method_repo_changes/PCE-IVFPQ.upstream.json`). `endor_pce.hpp`
  generates PCE-Net's training data (missing from the archive), runs the network and the
  search in C++, and `endor_pce_train.hpp` trains it as the authors' trainer does, in C++ on
  libtorch (until 2026-11-16, `endor_train.py` ran their trainer in PyTorch). See
  [src/methods/PCE-IVFPQ/README.md](../src/methods/PCE-IVFPQ/README.md).
