# ANNiE-faiss

ANNiE-simple-faiss and ANNiE-quantile-faiss: ANNiE (`src/methods/ANNiE/`) on the shared Faiss HNSW
graph that REM-HNSW, LAET-HNSW and DARTH+ search. They exist to compare ANNiE across the two HNSW
backends: ANNiE itself runs on the hnswlib graph.

ANNiE's search is its own traversal, not hnswlib's ordinary search: a best-first walk of the base
layer that adds every unvisited neighbour as a candidate, with no efSearch bound, until its turning
point (phase 1) and then until its predicted budget (phase 2). There is no Faiss loop to run it
in, so it is ported as such (`endor_annie_faiss.hpp`): its labels, turning-point tuning,
features, clustering coefficients and two-phase search run on Faiss's base-layer lists, with Faiss's
upper-layer descent (counted as REM-HNSW counts it), distance computer and visited table, and with
the distances ANNiE's hnswlib version sees (squared L2, or on inner product the lift
`|q|^2 + M^2 - 2 q.x`). The training features are the online search's own turning-point snapshot.
The rest is ANNiE's, reused from `src/methods/ANNiE/`: the feature row, the model input, the
LightGBM predictor, the budget and the trainer (`endor_annie_train.hpp`).

- **The runners** (`endor_annie_simple_faiss_runner.cpp`, `endor_annie_quantile_faiss_runner.cpp`,
  both in `endor_annie_faiss_common.hpp`) follow ANNiE's: coefficients once per graph, then for
  every k and tuning target the labels, turning point, features and model from the learning
  queries, then validation and testing of the evaluated targets. The two variants share their
  preparation within a sweep.

They are not in the default `METHODS`:

```bash
bash experiments/run_endor.sh experiments/endor.conf ANNiE-simple-faiss ANNiE-quantile-faiss
```

ANNiE's code is in `src/methods/ANNiE/`, which this folder reuses without changing it.
