# DR-Bench: SPANN-IVF

SPANN (Chen et al., NeurIPS 2021) keeps a fraction of the base vectors as heads, assigns every
vector to the postings of its nearest heads, and answers a query by searching the heads, then the
postings of the heads close enough to the query: its **query-aware pruning** searches the posting
of head `i` only if `dist(q, c_i) <= (1 + epsilon) dist(q, c_1)`, `c_1` the nearest head, up to a
cap of postings.

Endor runs that pruning rule on the shared Faiss IVF, as **SPANN-IVF**: the heads are the IVF's
centroids, ranked exactly by its flat coarse quantizer (as for every IVF method), the postings
are its lists, and the cap is `IVF_NPROBE`. The rule chooses each query's nprobe. SPANN's own
index (many small balanced postings, vectors replicated across them, a graph over the heads) is
not used, so the results measure the stopping rule on the same index as Quake, ConANN, REM-IVF,
LAET-IVF, Auncel, PCE-IVFPQ, DARTH+-IVF and PatienceEE-IVF.

The code is a port, not vendored: the rule is SPTAG's `SPANN::Index::SearchIndex`
(`AnnService/src/Core/SPANN/SPANNIndex.cpp`) at the commit in
[SPANN.upstream.json](../../../docs/method_repo_changes/SPANN.upstream.json), and `LICENSE` is
SPTAG's.

## Endor runner

```bash
bash experiments/build_endor.sh experiments/endor.conf SPANN-IVF
bash experiments/run_endor.sh experiments/endor.conf SPANN-IVF
```

`endor_spann_ivf.hpp` holds the rule, the search and the run; `endor_spann_ivf_runner.cpp` calls
it. For every k, a sweep of the epsilons in `SPANN_EPSILONS` (plus no pruning) on the tuning
queries freezes the cheapest epsilon whose mean tuning recall reaches each tuning target
(`TUNING_TARGET_RECALLS` with `TARGET_RECALLS`, in `tuned_targets.csv`), and the validation and
testing queries are searched with those of the evaluated targets. Epsilon 0 scans the nearest list
alone, the cheapest search, which the lowest tuning targets get. SPANN-IVF fits nothing. Each result row
records `lists_scanned`, the lists the rule kept for that query.
- **The rule.** A query ranks `IVF_NPROBE` lists by their centroids and scans them nearest first
  while `d_i <= (1 + epsilon)^2 d_1`, `d_i` the squared distance to the i-th centroid (SPTAG
  compares squared distances). When that limit is 0 (a query on its nearest centroid) nothing is
  pruned: SPTAG's guard, which upstream applies below 0.1 because its examples use integer
  vectors. `epsilon = -1` disables the rule, so the grid always holds plain IVF at the ceiling.
- **Epsilon.** The paper's rule bounds the distance, so here epsilon bounds the Euclidean
  distance and the squared comparison uses `(1 + epsilon)^2`, which means the same on every
  dataset. The paper's experiments, run with SPTAG, apply `1 + epsilon` to SPTAG's squared
  distance instead (its epsilon 7.0 for recall@10 is the `MaxDistRatio=8.0` of SPTAG's
  `docs/GettingStart.md`), so its values convert as `epsilon = sqrt(1 + epsilon_paper) - 1`:

  | Here (`SPANN_EPSILONS`) | 0 | 0.1 | 0.265 | 0.5 | 1 | 1.5 | 1.83 | 2 |
  |---|---|---|---|---|---|---|---|---|
  | `(1 + epsilon)^2` | 1 | 1.21 | 1.6 | 2.25 | 4 | 6.25 | 8 | 9 |
  | Paper's epsilon | 0 | 0.21 | 0.6 | 1.25 | 3 | 5.25 | 7 | 8 |

- **Inner product.** A ratio of inner products bounds nothing (they can be negative), so on
  inner-product datasets `d_i = |q|^2 + M^2 - 2 q.c_i`: the squared L2 distance between
  `q' = (q, 0)` and `c_i' = (c_i, sqrt(M^2 - |c_i|^2))`, with `M^2` the largest squared norm of a
  base vector or centroid. It orders the centroids as inner product does and is nonnegative. The
  shared IVF's inner-product centroids have norm 1, so when the base vectors are much longer the
  constant `M^2` brings the ratios close to 1 and the useful epsilons are small. On the synthetic
  fixtures of `scripts/tests/make_fixtures.py`, recall went from 0.3 to 0.99 between epsilon 0 and 0.01
  on inner product, and from 0.7 to 1 between 0 and 0.75 on L2, so `SPANN_EPSILONS` is dense
  below 0.05. Check the tuning sweeps (`tuning.csv`) of the real datasets for gaps.
- **Work.** As REM-IVF's: every coarse centroid (nlist) and every scanned vector.
- **Parallel search.** Every search keeps its buffers and Faiss statistics to itself and only
  reads the index, so tuning, validation and testing search `SEARCH_THREADS` queries at a time.

## History

The benchmark first ran SPANN itself, through SPTAG with its postings in memory (integrated in
`2b7bf751` from a collaborator's branch). On 2026-11-09 it was replaced by SPANN-IVF, to compare
the pruning rule on the shared IVF; SPTAG's tree, its runner and its build dependencies were
removed (see [DESIGN.md](../../../docs/DESIGN.md#local-changes-to-upstream-code)).
