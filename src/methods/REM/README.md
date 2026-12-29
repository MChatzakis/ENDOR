# REM: fixed-effort recall baselines

REM-HNSW and REM-IVF are two comparison entries implemented with the shared stock,
CPU-only Faiss tree (`src/commons/faiss/`, revision in [commons-faiss.upstream.json](../../../docs/method_repo_changes/commons-faiss.upstream.json)), which
LAET, Auncel and LIRA also link. They use native `IndexHNSWFlat` and `IndexIVFFlat`,
respectively. HNSW is a standalone graph; it is not the IVF coarse quantizer.

## Run

From the repository root:

```bash
# Both variants, with the settings of experiments/endor.conf:
bash experiments/run_endor.sh experiments/endor.conf REM-HNSW REM-IVF

# One variant:
bash experiments/run_endor.sh experiments/endor.conf REM-HNSW
```

The launcher builds the shared Faiss, then `endor_rem_hnsw_runner` and `endor_rem_ivf_runner` in
`build/REM/` at the repository root (or `$BUILD_DIR/REM/`). Both parse the common runner options, read data through
`ENDORDataLoader`, and write common measures, preparation costs, resolved options and
source/index/data fingerprints. Search and BLAS run on one thread; index construction uses `BUILD_JOBS`.

## Indexes

- HNSW uses `index/faiss-hnsw/<DATASET>/M32_efC500_<ip|l2>.index` by default (by the dataset's
  metric). It assigns IDs in base-file order, fixes the level RNG seed to 12345, and uses this pinned
  Faiss version's deterministic, level-bucketed builder. M and efConstruction are
  explicit. Loading checks every stored vector against its base row. LAET-HNSW
  searches the same graph; Ada-Ef, ANNiE and PiP use the separate hnswlib graph
  with the same construction parameters.
- IVF loads the same `index/faiss-ivf/<DATASET>/nlist1024_<ip|l2>.index` as Quake,
  ConANN, LAET-IVF and Auncel. The common loader validates every stored list ID/vector. If absent,
  it builds the index with explicit, shared k-means parameters.
- Index files are written to a temporary file and renamed once complete. Build costs are retained alongside
  the index; an imported index without known construction time records a blank
  build cost, never an invented zero.

## Mapping and measurement

For each k, the runner evaluates mean ID-based recall on its `tuning-default` queries
(1K, `TUNING_QUERIES`; REM needs no learning queries) and binary-searches a fixed effort
for each requested target. HNSW effort
is in `[k, HNSW_EF_SEARCH]`, with bounded queues and relative-distance stopping;
IVF effort is in `[1, IVF_NPROBE]`. HNSW binary search uses the usual monotone
recall assumption; it finds a verified boundary, not a guaranteed global minimum
over a potentially nonmonotone curve. Validation and testing queries are only searched.

If the ceiling's tuning mean is below the target, search uses that ceiling
and emits `target_reachable=0`. Otherwise it emits `1`. This flag describes the
tuning mean, not a guarantee for the validation or testing mean or for individual queries.
Extra CSV columns are `ef_search` or `nprobe`, `tuning_recall` (the tuning mean, under the
column name every method that chooses a setting uses), and `target_reachable`.

Each invocation measures a fresh `recall_effort.txt` per k for every tuning target
(`TUNING_TARGET_RECALLS` with `TARGET_RECALLS`); only the evaluated targets are searched.
Measured efforts are shared across targets within that invocation. The output records this
run's combined preparation cost; count each `(step, artifact)` once when aggregating.
No mapping is loaded from a previous invocation.

Search latency covers the native single-query search. Distance counts include:

- HNSW: all upper/base-layer evaluations plus the initial entry-point distance,
  which this pinned Faiss version omits from `hnsw_stats.ndis`.
- IVF: all `nlist` coarse-centroid comparisons plus scanned base vectors.

`bash scripts/tests/run_endor_integration.sh` exercises fresh preparation and shared-index reuse, k=10/100/250,
full-scan IVF, and unreachable targets under deliberately tight ceilings.
