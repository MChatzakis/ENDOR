# DR-Bench: Auncel

Auncel (NSDI'23) answers each IVF query under its own error bound, i.e. a recall target of
`1 - bound`. After each probed list it estimates how many of the current top-k are true
neighbours. For every candidate it sums the angles at which the bisectors to the next unprobed
lists cut into the candidate's ball, and maps that sum to a rank scaling through a curve
calibrated on training queries, plus `std_m` standard deviations of margin. Once the estimate
reaches the target, the query probes `multiplier ×` the lists probed so far, then stops. It also
counts as reached when the worst of the candidates the search keeps has not changed for
12 × target consecutive lists: upstream's experiments keep 100 candidates, their ground truth's
depth, whatever k is requested, and estimate the recall from the best k of them. The
calibration curves do not depend on the target, but `multiplier` and `std_m` were tuned by hand
for each dataset, k, and bound (`Auncel/hyperparameter.txt`). Upstream evaluates the bound per
query: a run passes when every search query reaches it.

Endor runs a port of Auncel onto the shared Faiss tree (`src/commons/faiss`), described below. The original code, a fork
of faiss 1.5.2, is not vendored: the method is `IVF_pro.{h,cpp}` (calibration curves and the
estimate), `profile.{h,cpp}` (training and per-query search) and the probing loop in
`IndexIVF.cpp`, at the commit in [Auncel.upstream.json](../../../docs/method_repo_changes/Auncel.upstream.json). The paper's "Faiss" baseline
(faiss 1.5.2 tuned on the worst query instead of the mean) is not part of Auncel and is not run.

## Endor runner

```bash
bash experiments/build_endor.sh experiments/endor.conf Auncel
bash experiments/run_endor.sh experiments/endor.conf Auncel
```

`endor_auncel_model.hpp` adapts the geometric angle/rank-scaling curves and stopping
rule from `Auncel/IVF_pro.cpp` and `Auncel/IndexIVF.cpp` onto the shared modern
Faiss IVF backend. Learning queries fit one curve set per k. For each tuning target
(`TUNING_TARGET_RECALLS` with `TARGET_RECALLS`), a finite sweep on tuning queries selects the scan
multiplier and standard-deviation margin (`AUNCEL_MARGINS`, -2 to 2: a negative margin stops before
the curves' mean estimate reaches the target) by minimum distance work meeting mean ID recall;
the evaluated targets search with theirs, and each result lists every tuning target's sweep. It includes a full-budget
endpoint and reports targets that remain unreachable. Validation and testing queries
never fit curves or select parameters. The original manual `hyperparameter.txt` is not used.

As upstream's, the search keeps more candidates than it returns: max(k, `AUNCEL_MAX_TOPK`),
100 in `experiments/endor.conf`. The recall estimate reads their best k, saturation stopping
watches the worst of all of them, and the search returns the best k; at k = 100 and above the
two are the same. The curves are fit on the same candidates, as upstream fits them: each
learning query is scanned with max(k, 100) candidates, and up to a quarter of them, ranked
within its true top max(k, 100), give the curves' observations, so every k up to 100 fits the
same curves. Until 2026-11-16 the port kept only k candidates in both, so a top-10 search watched
its 10th candidate where upstream watches its 100th, and its curves had 2 observations per
query where upstream's have 25.

On inner-product datasets, the raw-IP adaptation measures the query's distance to each
partition boundary as `(score(c0)-score(ci))/||c0-ci||` and uses Endor's nonnegative lifted
radius for candidate balls; neighbor ordering remains raw inner product. On L2 datasets the
boundaries are Auncel's own, the bisectors between centroids, at `(d(ci)-d(c0))/(2||c0-ci||)`
from the query (d its squared distances to them), with the Euclidean radius. Both retain
power-of-two training checkpoints, batches of 250 curve observations, the
next-15-boundaries angle sum, saturation stopping and the one-eighth-of-lists fallback.

Endor uses ground-truth **IDs** to obtain training ranks, exact bounded acos
instead of the old lookup table, the actual final-batch size for standard
deviation, and safe empty-curve/small-index handling. The recall estimate counts
valid candidates whose predicted rank lies within k, avoiding the legacy binary
search's edge cases. These are explicit adaptations; the original normalized-IP
geometric model is not applied directly to unnormalized GLOVE scores. Full-data
quality must be assessed from held-out results rather than inferred from the
paper's per-query bound.

Every scan counts all coarse comparisons and the vectors in each visited list.
Query-independent centroid geometry, learned curves and tuning grids are rebuilt for every invocation
with their preparation cost. The runner supports k up to 500 and the same
ENDORDataLoader splits, options and result files as the other Endor methods.

## Origin

The port is based on [pkusys/Auncel](https://github.com/pkusys/Auncel) at the commit in
[Auncel.upstream.json](../../../docs/method_repo_changes/Auncel.upstream.json), from the NSDI'23 paper "Fast, Approximate Vector Queries on Very
Large Unstructured Datasets" ([paper](https://www.usenix.org/conference/nsdi23/presentation/zhang-zili-0)).
`LICENSE` is the repository's license.
