# PiP-faiss

PiP (Patience in Proximity, `src/methods/PiP/`) inside Faiss's own HNSW search, on the shared
Faiss HNSW graph that REM-HNSW, LAET-HNSW and DARTH+ search. It exists to compare PiP across the
two HNSW backends: PiP itself runs on the hnswlib graph.

- **The search** is `src/endor/endor_faiss_hnsw_search.hpp`, Faiss's `HNSW::search` (bounded
  queue, default method) step by step, with Faiss's descent, candidate heap, top-k heap, visited
  table and distance kernels.
- **PiP's rule** (`endor_pip_faiss.hpp`) runs after each base-layer expansion on Faiss's top-k,
  as PiP's hnswlib version does: once the top-k is full, a counter grows while at least a
  `saturation` share of it is unchanged since the previous expansion, restarts otherwise, and the
  search stops when it reaches `patience`. efSearch (`HNSW_EF_SEARCH`) bounds the search.
- **The runner** (`endor_pip_faiss_runner.cpp`) is PiP's: for every k, the grid of `PIP_EF_SEARCH`
  × `PIP_PATIENCE` × `PIP_SATURATION` plus plain search (patience disabled) at each efSearch on
  tuning queries, one setting per tuning target (`tuned_targets.csv`), then validation and testing
  with those of the evaluated targets.

It is not in the default `METHODS`:

```bash
bash experiments/run_endor.sh experiments/endor.conf PiP-faiss
```

PiP's code and licence are in `src/methods/PiP/`; this folder adds only Endor code.
