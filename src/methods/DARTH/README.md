
<h2 align="center">Declarative Recall Through Early Termination for Approximate Nearest Neighbor Search</h2>

Approximate Nearest Neighbor Search (ANNS) presents an inherent tradeoff between performance and recall (i.e., result quality). Each ANNS algorithm provides its own algorithm-dependent parameters to allow applications to influence the recall/performance tradeoff of their searches. This situation is doubly problematic. 
First, the application developers have to experiment with these algorithm-dependent parameters to fine-tune the parameters that produce the desired recall for each use case. 
This process usually takes a lot of effort. Even worse, the chosen parameters may produce good recall for some queries, but bad recall for hard queries. 
To solve these problems, we present DARTH, a method that uses target declarative recall. DARTH uses a novel method for providing target declarative recall on top of an ANNS index by employing an adaptive early termination strategy integrated into the search algorithm. 
Through a wide range of experiments, we demonstrate that DARTH effectively meets user-defined recall targets while achieving significant speedups, up to 14.6x (average: 6.8x; median: 5.7x) faster than the search without early termination for HNSW and up to 41.8x (average: 13.6x; median: 8.1x) for IVF. 

<b>This paper appeared in [SIGMOD2026](https://2026.sigmod.org/).</b> A preprint is available on [arXiv](https://arxiv.org/abs/2505.19001v1#).


## DARTH+ in Endor-DR-Bench

The benchmark runs DARTH+, the journal extension of DARTH, in four variants, each built
from one runner file and `endor_darth_common.hpp`:

| Method | Runner | Index |
|---|---|---|
| DARTH+-HNSW | `endor_darth_plus_hnsw_runner` | Shared Faiss HNSW graph |
| DARTH+-IVF | `endor_darth_plus_ivf_runner` | Shared IVF index |
| DARTH+LB-HNSW | `endor_darth_plus_lb_hnsw_runner` | Shared Faiss HNSW graph |
| DARTH+LB-IVF | `endor_darth_plus_lb_ivf_runner` | Shared IVF index |

DARTH+ predicts the current recall with a LightGBM model, from features of the search state
and of the query vector, and stops once the prediction reaches the target. Its training
traces are logged more often as recall grows and stop 30% after recall first reaches 1.
DARTH+ with lower bounds (DARTH+LB) switches to a lower-quantile model (the 0.1 quantile)
once the regression model reaches the target, and stops on that lower bound.

`experiments/build_endor.sh` builds the runners with DARTH's Faiss fork (`faiss/`), and
`experiments/run_endor.sh` runs them. For every k a runner:

1. records DARTH+'s training trace of the learning queries (queries run in parallel, with
   `BUILD_JOBS` threads);
2. trains its LightGBM models in C++, as DARTH+'s Python trainers did (`LGBMRegressor`
   defaults, 100 rounds, seed 42): the regression model, and for DARTH+LB also the
   lower-quantile model;
3. derives each target's prediction intervals from the same training trace, from the average
   distance count at which the learning queries first reach it: the first prediction after
   half of it, and predictions at least a tenth of it apart. DARTH+ uses no tuning queries;
4. searches validation and testing queries one at a time with DARTH+'s search.

Traces, models and intervals are rebuilt under a fresh `work/<DATASET>/run-XXXXXX/`
workspace on every invocation; DARTH+ and DARTH+LB on the same index share them within one
invocation (DARTH+LB trains only its lower-quantile model on top). A missing shared index (IVF or HNSW) is built by the index
builder (`src/endor/index_builder/`) with the shared Faiss, not with DARTH's fork, as for every
runner. The
model features are listed once, in `faiss/impl/DeclarativeRecall.h`, in the order the
predictors pass them to LightGBM; the trainer reads those columns by name.

The settings (training rounds and seed, the lower-bound quantile, the trace cutoff and the trace
logging intervals) are the `DARTH_*` entries of `METHOD_SETTINGS` in `experiments/endor.conf`.
Endor searches up to efSearch 5000 and all IVF lists, so a GloVe query runs about 240K HNSW or
1.2M IVF distance computations, far longer than in the papers; the logging intervals are scaled
up to keep traces at a few thousand rows per query. A dataset's IVF traces use
`DARTH_IVF_LOGGING_<DATASET>` instead when the config sets it: on T2I100M and DEEP100M, whose IVF
lists are ten times longer than T2I10M's, ten times sparser than `DARTH_IVF_LOGGING`, and on
T2I50M and DEEP50M five times sparser (since 2026-12-27; earlier 50M runs used
`DARTH_IVF_LOGGING`, so their traces had about five times the rows per query of the other sizes).
Their traces stay near T2I10M's rows per query; with the usual intervals, the 100M k=250 trace
would be about 700M rows, more than the machine's memory when training reads the whole trace.
Their results record every setting, and their IVF traces used their own.

## Changes from the published code

The code is branch `journal-revision` of `DARTH-priv` (commit in [DARTH.upstream.json](../../../docs/method_repo_changes/DARTH.upstream.json)). FAISS is
upstream commit `64c43d731ee2683d310ec8f6f36c404d62de3b84` plus DARTH's changes in
`impl/DeclarativeRecall.{h,cpp}`, `impl/HNSW.{h,cpp}`, `IndexHNSW.{h,cpp}`, `IndexIVF.{h,cpp}`
and `faiss/CMakeLists.txt`.

- **Removed:** DARTH itself (its predictors, fixed-interval traces and searches), since the
  benchmark runs DARTH+; LAET, REM, plain and naive-early-stop searches, conformal intervals, the
  high-quantile model, noisy and calibration queries, the extra training features (LAET's
  and the ablation statistics), the diagnostic RDE/TDR/NRS log columns, the standalone
  drivers and scripts, the Python trainers, and FAISS's GPU, Python and C API parts.
- **Training in C++:** the runners train the LightGBM models through LightGBM's C API. On
  the same traces this gives the same models as the Python trainers. The HNSW Python
  trainers listed the features in a different order from the predictors (`avg_dist` and
  `furthest_dist` swapped; `p25, p50, p75` instead of `median, p25, p75`); the shared feature
  lists fix that.
- **Parallel queries:** batch searches and trace recording run queries in parallel. Each
  query's log rows are written in query order, so the output does not depend on the thread
  count. LightGBM models are loaded with a prediction buffer for every thread.
- **Inner product:** the furthest-distance feature started from the smallest positive float,
  so it was a constant when HNSW's (negated) inner-product distances are all negative; it now
  starts from the lowest float.
- **Distance counts:** HNSW searches also count the entry point and the upper-level greedy
  steps, and IVF searches count the distances computed rather than whole list sizes. The
  predictors' own features are unchanged.
- **Model memory:** the DARTH+ predictors (HNSW and IVF, in `impl/DeclarativeRecall.h`) never
  freed their LightGBM models, so each of the runner's per-thread searchers leaked them, target
  after target. They free them now, and cannot be copied. Search results are unchanged.

## Contributors
* [Manos (Emmanouil) Chatzakis](https://mchatzakis.github.io/) (LIPADE, Universite Paris Cite)
* [Yannis Papakonstantinou](https://www.linkedin.com/in/yannispapakonstantinou/) (Google Cloud)
* [Themis Palpanas](https://helios2.mi.parisdescartes.fr/~themisp/) (LIPADE, Universite Paris Cite)

## Reference
To cite our work, please use:
```
@article{chatzakis2025darth,
    title={DARTH: Declarative Recall Through Early Termination for Approximate Nearest Neighbor Search}, 
    author={Manos Chatzakis and Yannis Papakonstantinou and Themis Palpanas},
    year={2025},
    eprint={2505.19001},
    archivePrefix={arXiv},
    primaryClass={cs.DB},
    url={https://arxiv.org/abs/2505.19001}, 
}
```

## About
This repository contains the implementation and integration of DARTH in the FAISS library, developed by Facebook Research. 
All original FAISS code and components remain under their respective licenses and rules as selected by the developers. 
Please refer to the FAISS license for details regarding using the original library. 
We do not claim any ownership or rights over the original FAISS library: all rights and acknowledgments are retained by the original authors.
