# LAET in Endor

Both LAET-IVF and LAET-HNSW run through the common benchmark protocol:

```bash
bash experiments/build_endor.sh experiments/endor.conf LAET-IVF LAET-HNSW
bash experiments/run_endor.sh experiments/endor.conf LAET-IVF LAET-HNSW
```

`endor_laet_common.hpp` ports the learned stopping rules from LAET's
`faiss-learned-termination/IndexIVF.cpp` and `HNSW.cpp` to the shared modern Faiss
backend that REM also uses (`src/commons/faiss`), and `endor_laet_train.hpp` ports its
`benchs/learned_termination/train_gbdt.py`: the runner trains the model in C++, with LightGBM's
C API (until 2026-11-16, a Python script, `endor_train.py`, trained it in a subprocess; given that
script's inputs, the C++ trainer writes the same model files as it did on the same LightGBM
library). It loads the shared IVF or Faiss HNSW file,
verifies stored vectors/IDs, and uses the LightGBM C API. The original fork (faiss 1.5.2
with Python 2/SWIG and a bundled LightGBM 2.3) is not vendored; [LAET.upstream.json](../../../docs/method_repo_changes/LAET.upstream.json)
records its repository and commit, and `LICENSE` is its license. Configure the current
LightGBM C library as documented in the root README.

For each k, learning queries generate LAET's query/intermediate-distance features
and nearest-neighbor work labels. IVF labels are the rank of the list containing
the nearest ground-truth ID; HNSW labels are log2 of layer-zero distance work
needed to find that ID. A neighbor the whole HNSW search does not reach receives a
label censored at the work that search spent. `LAET_ROUNDS` controls boosting
rounds. Models are trained once per k and prediction point and reused across recall targets.

The finite grid of prediction points × multipliers is evaluated against actual mean ID recall@k on
the separate tuning split. Every tuning target (`TUNING_TARGET_RECALLS` with `TARGET_RECALLS`, in
`tuned_targets.csv`) selects the feasible setting with least mean distance work; a missing feasible
setting is explicitly reported. Validation and testing search with the settings of the evaluated
targets. Validation
and testing queries never train or select parameters. Model features, models, tuning sweeps
and preparation costs are rebuilt in a fresh work directory on every invocation.

Adaptations from the original code:

- Neighbor ordering uses the shared index's metric: raw inner products, or squared L2. On
  inner product, distance features use the nonnegative lift `||q||² + M² - 2<q,x>`, with M
  bounding base and, for IVF, centroid norms; on L2 they are the squared distances, as upstream.
  Training and inference use identical features; base vectors are not normalized.
- The feature checkpoint (prediction point) is tuned, with one model each:
  `LAET_IVF_PREDICT_AFTER` IVF lists (1, 2, 4, 8; the paper's is 8), at most the nprobe cap, or
  `LAET_HNSW_PREDICT_AFTER` HNSW distance evaluations (50 to 1000; the paper's is 1000), at most
  max(1, layer-zero cap/4). Early points with small multipliers reach the lowest tuning targets,
  which a single checkpoint at 8 lists or 1000 distances cannot. Short indexes clamp
  centroid ranks; k<10 uses the k-th result; incomplete heaps use a finite upper
  bound for missing distance features.
- HNSW keeps LAET's greedy upper-layer descent, but its layer-zero search is bounded
  by `HNSW_EF_SEARCH`, the ceiling of every HNSW method, as plain HNSW's: it keeps the
  efSearch nearest nodes found, and ends once its nearest candidate is farther than all of
  them. (LAET's unbounded candidate queue had no such end, so its only ceiling was a distance
  cap.) Budgets are checked after every distance, so a search never exceeds its budget.
  `LAET_MAX_DISTS` (and the base size) is only a guard above a full efSearch search.
  Reported work also includes entry/upper-layer comparisons.
- IVF stops at the predicted list budget times the tuned multiplier, capped
  by `IVF_NPROBE`. Feature extraction and model inference are inside search time.

This is a recall@k-tuned adaptation of LAET's nearest-neighbor predictor,
not a change of its training label to a recall guarantee. Full-dataset model
quality and target shortfalls remain empirical benchmark results to measure.
