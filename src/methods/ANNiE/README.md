
# DR-Bench: online ANNiE

Upstream ANNiE predicts each query's budget offline and `search_real_annie` reads it from a
file. The Endor runners (`endor_annie_simple_runner.cpp`, `endor_annie_quantile_runner.cpp`)
run the method as one online search instead, with the code in `src/annie_e2e.h`: phase 1 to
the turning point, feature extraction and LightGBM inference inside the search, then phase 2
until the predicted number of distance computations (NDC) is spent. ANNiE-simple uses L1
regression on log NDC, which predicts the median budget, so about half of the queries reach
the target. ANNiE-quantile uses ANNiE's quantile model at `ANNIE_QUANTILE` (the "RTG probability"),
so about that fraction of queries reaches the target. Phase 2 has no efSearch bound: it stops
only when the budget is spent or no candidate is left, so `HNSW_EF_SEARCH` does not limit it.

Preparation, on the learning queries and rebuilt in a fresh work directory on every invocation:

1. **Clustering coefficients** of the shared HNSW graph: C++ port of `calc_cluster_coef.py`.
2. **Labels** (per k and target): NDC each learning query needs to hold ⌈r·k⌉ true neighbours,
   from the upstream label search.
3. **Turning point** (per k and target): `(update_k, window_size)` whose median phase-1 NDC is
   20% of the label, by `define_wk.cpp`'s procedure.
4. **Model** (per k, target and loss): the 22 ANNiE features at the turning point plus the
   query vector, regression on log NDC with `annie-train.py`'s parameters for the chosen loss
   (`l1`, `quant0.9`, `quant0.95` or `quant0.99`). Steps 1–3 do not depend on the loss, but each
   variant computes them in its own fresh invocation.

Steps 2–4 run for every tuning target (`TUNING_TARGET_RECALLS`, 0.05 to 0.99, with
`TARGET_RECALLS` added), as for every method with a per-target setting: a deployment needs a model
for any target it may be asked for. Only `TARGET_RECALLS` are searched, and each result lists the
preparation of the tuning-only targets too (DESIGN.md "Tuning targets"). Until 2026-12-20 the
runners fitted the evaluated targets only.

The model trains in the runner, in C++ (`endor_annie_train.hpp`, Endor's port of
`annie-train.py`, with LightGBM's C API), as `annie-train.py` trains it: the same parameters,
the log of the label, scikit-learn's 10% validation split (`train_test_split(test_size=0.1,
random_state=36)`, reproduced exactly) and LightGBM's early stopping after 200 rounds without a
lower validation L1 error. Until 2026-11-16 a Python script (`annie_train_e2e.py`) trained it in
a subprocess; given that script's inputs, the C++ trainer writes the same model files as it did
on the same LightGBM library.

The trainer drops capped labels, as `annie-train.py` does; if at most one label is uncapped, it
trains on every row instead of failing, so budgets go to the cap (an Endor fallback).

The learning queries are the first 80K of the shared learning pool (`LEARNING_QUERIES`), as
they are. Upstream also selects its training queries by difficulty
(`build_workloads.py`): it drops candidates harder than the 99th percentile of the real queries'
labels and samples evenly across 20 bins of label. Endor does not, because that bound comes from
the test queries and the pool is already used whole; the reasons and the cost are in
[DESIGN.md](../../../docs/DESIGN.md#annies-training-queries).

Upstream's workflow below (its launcher scripts in `script/`, the C++ programs in `src/` they
ran, and its Python scripts) was removed, since the runners use none of it: `src/annie_e2e.h` and
`endor_annie_train.hpp` port the parts they need. All of it is in the upstream repository at the
commit in [ANNiE.upstream.json](../../../docs/method_repo_changes/ANNiE.upstream.json), which
also names the upstream files each port comes from.

---

# [VLDB'26] ANNiE: A Learned Query Cost Estimator for Graph-Based ANNS Indexes

ANNiE is a learned query cost estimator for graph-based ANNS indexes. 
It can predict the query effort (the number of distance computations) for a given query on a given index.

Specifically, ANNiE needs a training set of queries which are subject to the same distribution of the queries to train the model.
Usually, ANNiE trains a model for each index and each recall target, and each RTG probability (i.e., how many percent of the queries are expected to reach the recall target).
By default, around 50% of the queries can reach the recall target. Users can increase the RTG probability to change this proportion.

This libaray is forked from [hnswlib](https://github.com/nmslib/hnswlib).


## Workflow

0.1 generate the training set (if no public one): python augment_GMM.py
0.2 calculate the ground truth of the train/query set: ./script/compute_gt.sh
0.3 build index: ./script/index_hnsw.sh
0.4 calculate the clustering coefficients for the graph: python calc_clustering_coef.py


1. calculate query effort labels on the original query set to get the bounds, and the training set: ./script/collect_qe_label.sh
2. define the parameter w and k: define_wk.sh (only training set)
3. generate the features: generate_gbdt_feat.sh (training set + query set)
4. train the models and get the test result: python annie-train.py
5. test the query performance: search_real_annie.cpp


## Endor runner

From the repository root, run:

```bash
bash experiments/run_endor.sh experiments/endor.conf ANNiE-simple
```

This config builds the native C++ runner with CMake and runs the complete k/target
sweep against the shared index cache. See the [benchmark README](../../../README.md#running-the-benchmark)
for dependencies, full-run settings, preparation/result formats and the documented
adaptations to inner-product and L2 datasets (docs/DESIGN.md).

Use `ANNiE-quantile` for the quantile variant.
