# ConANN in Endor

The code is from [soniahorchidan/conann](https://github.com/soniahorchidan/conann) at the
commit in [ConANN.upstream.json](../../../docs/method_repo_changes/ConANN.upstream.json) (Horchidan et al., PVLDB 2026).

ConANN uses its conformal risk-control implementation in `conann/faiss/` and the
shared IVF index, by the dataset's metric. Its score is the k-th distance over a largest
distance: on inner product the lifted squared distance over `(|q| + M)²`; on L2 the squared
distance over `MAX_DISTANCE`, estimated from the data as upstream's evaluator does
(`endor_conann.hpp`). The Endor runner reads the common ENDORDataLoader
splits: learning selects regularization, tuning fits the conformal threshold of every tuning
target (`TUNING_TARGET_RECALLS` with `TARGET_RECALLS`; each result lists every threshold it
calibrated), and validation and testing are only searched, with the thresholds of the evaluated
targets.

Score-table preparation uses up to `BUILD_JOBS` independent queries at a time,
each through the original single-query scoring path. A batch holds at most one
query trace per worker, and the calling thread writes completed traces in query
order. `BUILD_JOBS=1` runs serially; `SEARCH_THREADS` controls evaluation instead.
Preparation prints its query count at the start, after completed batches roughly
every 30 seconds, and at completion. It still scans every configured list for
every learning/tuning query, separately for each k.

From the repository root:

```bash
bash experiments/build_endor.sh experiments/endor.conf ConANN
bash experiments/run_endor.sh experiments/endor.conf ConANN
```

The launcher also builds automatically. Configure paths, query counts, k values
and recall targets in a copy of `experiments/endor.conf`. Without method names,
`experiments/run_endor.sh` runs every method in the config's `METHODS`, one at a time.

`endor_conann_runner.cpp` writes the common recall, distance count, RDE, DR,
latency and preparation files. Distance counts include coarse selection and
scanned base vectors. A finite-sample risk bound that cannot be met triggers an
explicit full-scan fallback. When the score after the first probed list already exceeds the
threshold, ConANN returns the results of the lists before it (`conann/faiss/IndexIVF.cpp`, the
early-stopping branch), so the query returns no results; it is charged every centroid and
that first list.

The original evaluator in `conann/eval/error.cpp` remains available for standalone
experiments; its optional prebuilt-IVF and exact-count interfaces use neutral
names. The authors' faiss 1.9.0 baseline, comparison-specific launchers and data
converters have been removed (see [ConANN.upstream.json](../../../docs/method_repo_changes/ConANN.upstream.json)); use the
common integration tests and result validator documented in the root README.
