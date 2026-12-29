# Ada-Ef-faiss

Ada-Ef (`src/methods/Ada-Ef/`) inside Faiss's own HNSW search, on the shared Faiss HNSW graph
that REM-HNSW, LAET-HNSW and DARTH+ search. It exists to compare Ada-Ef across the two HNSW
backends: Ada-Ef itself runs on the hnswlib graph.

- **The search** is `src/endor/endor_faiss_hnsw_search.hpp`, Faiss's `HNSW::search` (bounded
  queue, default method) step by step, with Ada-Ef's two phases as hooks (`endor_ada_ef_faiss.hpp`).
  While it records its first `ADAEF_STATICS_LENGTH` base-layer distances (as `1 - q.x`, the
  distance Ada-Ef's model expects), Faiss's stopping rule is lifted and the candidate heap keeps
  every node it adds. Then the query's score picks an efSearch in the target's table (at least the
  table's weighted-average ef), the heap is resized to it, and the search goes on as Faiss's.
- **The table** is fit as Ada-Ef's `EfAdapter` fits it, with Faiss searches in place of
  hnswlib's: the adaptive search at efSearch k and 1.5k, then plain searches at larger ones per
  score group, within `HNSW_EF_SEARCH`. It is saved in `EfAdapter`'s format, so Ada-Ef's own
  `EfAdapter`, `Sketch` and score calculator are used unchanged.
- **The runner** (`endor_ada_ef_faiss_runner.cpp`) follows Ada-Ef's: the base's distance moments
  (computed from the mapped base without copying it, `../Ada-Ef/endor_ada_ef_moments.hpp`), a
  table for every k and target from the learning queries, then validation and testing. As Ada-Ef,
  it runs on inner-product datasets only.

It is not in the default `METHODS`:

```bash
bash experiments/run_endor.sh experiments/endor.conf Ada-Ef-faiss
```

Ada-Ef's code and licence are in `src/methods/Ada-Ef/`, which this folder reuses (its distance
model, score calculator, table format and Sketch) without changing it.
