# PatienceEE: early exit by patience

## Endor runner (PatienceEE-IVF)

```bash
bash experiments/build_endor.sh experiments/endor.conf PatienceEE-IVF
bash experiments/run_endor.sh experiments/endor.conf PatienceEE-IVF
```

The runner, `endor_patienceee_ivf_runner.cpp` (all the work is in `endor_patienceee.hpp`),
searches the shared Faiss IVF index with this fork's rule-only early exit, without its LightGBM
exit models. For each k it tunes patience and tolerance on the tuning queries (`PEE_PATIENCE` and
`PEE_TOLERANCE` in `experiments/endor.conf`), within the shared nprobe (`IVF_NPROBE`). For each
tuning target (`TUNING_TARGET_RECALLS` with `TARGET_RECALLS`, in `tuned_targets.csv`) it freezes the
setting with the least mean distance work that meets the target's mean recall, and searches
validation and testing with those of the evaluated targets. Its earliest stop is after two lists
(patience 1), which the lowest tuning targets get. Plain IVF (patience disabled, written
`patience=0`) is always in the grid; unreachable targets are reported (`target_reachable=0`).

- **The rule.** A search probes lists in order of centroid distance and stops once at least
  `tolerance * k` of its top-k IDs have stayed the same for `patience` consecutive probed lists.
  Two Endor changes to the fork (`faiss/IndexIVF.cpp`): the first list is not stable (upstream
  counted it as stable, with nothing to compare it to, so patience 1 always stopped after one
  list), and neither is a list after which the top-k is still incomplete (upstream matched its
  `-1` padding as unchanged neighbours). So at least `patience + 1` lists are scanned, and an
  early exit always returns k results.
- **Work.** As REM-IVF's: every coarse centroid (nlist) and every scanned vector.
- **Calls.** `IndexIVF::search` for one query: the coarse search, then
  `search_preassigned_with_early_stopping` (or `search_preassigned` when patience is disabled),
  with per-call statistics and early-exit buffers (never the fork's process-wide
  `indexIVF_stats`), so `SEARCH_THREADS` queries can be searched at a time, each on one thread,
  in tuning, validation and testing alike, as for every method
  ([Tuning](../../../docs/DESIGN.md#tuning)).
- **Index file.** Faiss 1.7.4 reads the shared `IndexIVFFlat` file
  (see [Index cache](../../../docs/DESIGN.md#index-cache)).
- **Local changes** (also in [DESIGN.md](../../../docs/DESIGN.md#local-changes-to-upstream-code)):
  the top-level `CMakeLists.txt` adds the runner and the check, links OpenMP (for the search
  threads), turns off Python, the C API and
  upstream's tests, finds LightGBM's headers and library (the fork's `IndexIVF.h` includes
  LightGBM's C++ headers, `LightGBM/boosting.h`; the headers are a system include of the
  runner, searched after the fork's own, so a prefix that also holds a faiss installation does
  not shadow them) and defines `MM_MALLOC=1`, as LightGBM's own x86
  build does. `faiss/impl/HNSW.cpp`: a namespace-scope lambda changed from `[&]` to `[]` so the
  file compiles. `faiss/IndexIVF.cpp`: the two rule changes above. No other file of the fork is
  changed; upstream's tests, benchmarks, demos,
  tutorials, C API, Python bindings and `early_exit/` experiment code are removed (listed in
  DESIGN.md).
- **Not used.**
  - The HNSW early exit (`faiss/impl/HNSW.cpp`). It compares the top-k against an uninitialized
    `previous_I` buffer, so its searches are nondeterministic; it is left as upstream.
  - The exit classifier and regressor.
  - Early exit after a fixed number of lists (`exit_index > 0`), whose buffer offsets overlap
    across threads and grow past their buffers (`IndexIVF.cpp`). Rule-only search with
    `exit_index = 0` does not reach that code.

The code is [francescobusolin/faiss_pEE](https://github.com/francescobusolin/faiss_pEE) at the
commit in [PatienceEE.upstream.json](../../../docs/method_repo_changes/PatienceEE.upstream.json), a fork of faiss 1.7.4.
Upstream's README follows.

# Early Exit
The instructions for the proof-of-concept code of our CIKM 2024 submission are on the [EARLYEXIT.md](https://github.com/francescobusolin/faiss_pEE/blob/aedf7dcd0e384f30038876c3930a60dd13faeabf/EARLYEXIT.md) page (upstream; that code, `early_exit/`, is not in this tree).

What follows is the original faiss documentation

# Faiss

Faiss is a library for efficient similarity search and clustering of dense vectors. It contains algorithms that search in sets of vectors of any size, up to ones that possibly do not fit in RAM. It also contains supporting code for evaluation and parameter tuning. Faiss is written in C++ with complete wrappers for Python/numpy. Some of the most useful algorithms are implemented on the GPU. It is developed primarily at Meta's [Fundamental AI Research](https://ai.facebook.com/) group.

## News

See [CHANGELOG.md](CHANGELOG.md) for detailed information about latest features.

## Introduction

Faiss contains several methods for similarity search. It assumes that the instances are represented as vectors and are identified by an integer, and that the vectors can be compared with L2 (Euclidean) distances or dot products. Vectors that are similar to a query vector are those that have the lowest L2 distance or the highest dot product with the query vector. It also supports cosine similarity, since this is a dot product on normalized vectors.

Some of the methods, like those based on binary vectors and compact quantization codes, solely use a compressed representation of the vectors and do not require to keep the original vectors. This generally comes at the cost of a less precise search but these methods can scale to billions of vectors in main memory on a single server. Other methods, like HNSW and NSG add an indexing structure on top of the raw vectors to make searching more efficient.

The GPU implementation can accept input from either CPU or GPU memory. On a server with GPUs, the GPU indexes can be used a drop-in replacement for the CPU indexes (e.g., replace `IndexFlatL2` with `GpuIndexFlatL2`) and copies to/from GPU memory are handled automatically. Results will be faster however if both input and output remain resident on the GPU. Both single and multi-GPU usage is supported.

## Installing

Faiss comes with precompiled libraries for Anaconda in Python, see [faiss-cpu](https://anaconda.org/pytorch/faiss-cpu) and [faiss-gpu](https://anaconda.org/pytorch/faiss-gpu). The library is mostly implemented in C++, the only dependency is a [BLAS](https://en.wikipedia.org/wiki/Basic_Linear_Algebra_Subprograms) implementation. Optional GPU support is provided via CUDA, and the Python interface is also optional. It compiles with cmake. See [INSTALL.md](INSTALL.md) for details.

## How Faiss works

Faiss is built around an index type that stores a set of vectors, and provides a function to search in them with L2 and/or dot product vector comparison. Some index types are simple baselines, such as exact search. Most of the available indexing structures correspond to various trade-offs with respect to

- search time
- search quality
- memory used per index vector
- training time
- adding time
- need for external data for unsupervised training

The optional GPU implementation provides what is likely (as of March 2017) the fastest exact and approximate (compressed-domain) nearest neighbor search implementation for high-dimensional vectors, fastest Lloyd's k-means, and fastest small k-selection algorithm known. [The implementation is detailed here](https://arxiv.org/abs/1702.08734).

## Full documentation of Faiss

The following are entry points for documentation:

- the full documentation can be found on the [wiki page](http://github.com/facebookresearch/faiss/wiki), including a [tutorial](https://github.com/facebookresearch/faiss/wiki/Getting-started), a [FAQ](https://github.com/facebookresearch/faiss/wiki/FAQ) and a [troubleshooting section](https://github.com/facebookresearch/faiss/wiki/Troubleshooting)
- the [doxygen documentation](https://faiss.ai/) gives per-class information extracted from code comments
- to reproduce results from our research papers, [Polysemous codes](https://arxiv.org/abs/1609.01882) and [Billion-scale similarity search with GPUs](https://arxiv.org/abs/1702.08734), refer to the [benchmarks README](https://github.com/francescobusolin/faiss_pEE/blob/aedf7dcd0e384f30038876c3930a60dd13faeabf/benchs/README.md). For [
Link and code: Fast indexing with graphs and compact regression codes](https://arxiv.org/abs/1804.09996), see the [link_and_code README](https://github.com/francescobusolin/faiss_pEE/blob/aedf7dcd0e384f30038876c3930a60dd13faeabf/benchs/link_and_code)

## Authors

The main authors of Faiss are:
- [Hervé Jégou](https://github.com/jegou) initiated the Faiss project and wrote its first implementation
- [Matthijs Douze](https://github.com/mdouze) implemented most of the CPU Faiss
- [Jeff Johnson](https://github.com/wickedfoo) implemented all of the GPU Faiss
- [Lucas Hosseini](https://github.com/beauby) implemented the binary indexes and the build system
- [Chengqi Deng](https://github.com/KinglittleQ) implemented NSG, NNdescent and much of the additive quantization code.
- [Alexandr Guzhva](https://github.com/alexanderguzhva) many optimizations: SIMD, memory allocation and layout, fast decoding kernels for vector codecs, etc.

## Reference

Reference to cite when you use Faiss in a research paper:

```
@article{johnson2019billion,
  title={Billion-scale similarity search with {GPUs}},
  author={Johnson, Jeff and Douze, Matthijs and J{\'e}gou, Herv{\'e}},
  journal={IEEE Transactions on Big Data},
  volume={7},
  number={3},
  pages={535--547},
  year={2019},
  publisher={IEEE}
}
```

## Join the Faiss community

For public discussion of Faiss or for questions, there is a Facebook group at https://www.facebook.com/groups/faissusers/

We monitor the [issues page](http://github.com/facebookresearch/faiss/issues) of the repository.
You can report bugs, ask questions, etc.

## Legal

Faiss is MIT-licensed, refer to the [LICENSE file](https://github.com/facebookresearch/faiss/blob/main/LICENSE) in the top level directory.

Copyright © Meta Platforms, Inc. See the [Terms of Use](https://opensource.fb.com/legal/terms/) and [Privacy Policy](https://opensource.fb.com/legal/privacy/) for this project.
