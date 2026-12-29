# DR-Bench: QBAT-IVF

Model-based query budget autotuning ([Bae et al., PVLDB 19(11), 2026](https://research.google/pubs/qbat-model-based-query-budget-autotuner-for-clustering-based-approximate-nearest-neighbor-search/)).
Before a query scans anything, a model predicts its budget, the number of nearest IVF lists it
needs, from two features of its distances to the centroids. The search scans that many lists
times a factor, which is tuned per target.

The authors' code is not public. `endor_qbat.hpp` implements the paper's QBAT (ML) in its
consistency mode, from Sections 4.1 to 4.3.

## Endor runner

```bash
bash experiments/build_endor.sh experiments/endor.conf QBAT-IVF
bash experiments/run_endor.sh experiments/endor.conf QBAT-IVF
```

The runner (`endor_qbat_ivf_runner.cpp`, with `endor_qbat.hpp`) works on the shared IVF index.
For every k and target, in this invocation's work directory:

1. **Training budgets and features** (`training_rows`), on the learning queries
   (`LEARNING_QUERIES[QBAT-IVF]`, 8K):
   - a query's budget is the fewest nearest lists whose scan finds ceil(target x k) of its k
     nearest neighbours, from its ground truth (the paper's consistency mode);
   - from the budgets come three ranks: N, the 99th percentile, and p20 and p80, the 20th and
     80th percentiles;
   - a query's features are its nearest centroid's distance over its mean distance to the N
     nearest centroids, and the standard deviation of its distances to the centroids ranked p20
     to p80 (`rows.csv`; the ranks in `ranks.txt`).
2. **Model** (`model.txt`): LightGBM's quantile regression at alpha 0.5, which predicts the
   median budget for the features.
3. **Tuning:** the factor on the predicted budget, swept over `QBAT_FACTORS` plus the nprobe cap
   on the tuning queries; the cheapest factor whose mean recall reaches the target is chosen.
   Steps 1 to 3 run for every tuning target (`TUNING_TARGET_RECALLS` with `TARGET_RECALLS`); each
   result lists the models and sweeps of the tuning-only targets too, and only the evaluated
   targets are searched.
4. **Search** of the validation and testing queries, one at a time: distances to the centroids,
   the two features, the model's prediction, then a scan of ceil(max(1, prediction) x factor)
   lists, at most `IVF_NPROBE`, continued until the top-k is full.

Result columns: `lists_scanned`, `predicted_budget` (the model's output) and `budget_factor`.
Distance counts include the centroids.

## What follows the paper

- **Features** (Section 4.2): the nearest centroid's distance normalized by the mean distance to
  the N candidate centroids, and the standard deviation of the distances ranked p20 to p80 of the
  training budgets. N is the budget that suffices for 99% of the training queries. The paper's
  ablation (Table 3) found that adding more distances or percentiles does not help and that both
  features are needed.
- **Budgets** (Section 4.1, consistency mode): the smallest budget at which each query reaches the
  target recall on its own.
- **Model** (Section 4.3): LightGBM quantile regression at alpha 0.5. The paper gives no other
  settings, so LightGBM's defaults are used (100 rounds of 31 leaves). One model per k and
  target, since the budgets depend on both.
- **Training queries:** 8K. The paper trains on 80% of each dataset's queries, 8,000 on BigANN
  and Text2Image (Section 4.3 and Section 5), and finds 5-10% of a workload already enough (Fig. 15).

## How it differs from the paper

- **No public code:** this is an implementation of the paper's description, not a port.
- **The factor:** QBAT uses the predicted budget as it is. Endor tunes a factor on it, as for
  PCE-IVFPQ's scaling factor, so that the mean recall on the tuning queries reaches the target;
  the grid includes 1, which is QBAT as published, and the cap, a full scan.
- **Consistency mode only:** the paper's performance mode, which spreads the budget across queries
  to minimize the total under an average recall (Algorithm 1, a dynamic program), is not
  implemented. Endor's targets are average recalls, which is performance mode's goal; consistency
  mode spends on each hard query until it reaches the target.
- **QBAT (HR) is not implemented:** the paper's interpretable formula, found with AlphaEvolve. The
  paper presents QBAT (ML) as the more accurate model (lower per-query recall error in Fig. 11).
- **Index:** the shared IVF-Flat; the paper evaluated ScaNN and Faiss IVF-PQ (8-bit codes). The
  budget is the number of lists scanned, its nprobe. Every centroid's distance is computed, so the
  paper's candidate set of N centroids only shapes the features.
- **Distances on inner product:** the lifted distance `sqrt(|q|^2 + M^2 - 2 q.c)`, M the largest
  norm of a base vector or centroid, which ranks the centroids as the shared IVF does (as LAET's
  and PCE-IVFPQ's features). On L2, the Euclidean distance.
- **Percentiles and ranks:** nearest-rank percentiles of the training budgets; the deviation always
  spans at least two ranks, and N at least p80.

The settings are `QBAT_FACTORS` in `METHOD_SETTINGS` (`experiments/endor.conf`).
