# Generated workloads

GLOVE1M and DEEP10M each have 1,000 `easy`, `medium`, `hard` and `veryhard` queries, with
5,000 ground-truth neighbour IDs and scores/distances per query (309 MiB total). The queries
and IDs match the saved paper results; the score/distance files were not separately verified
against those results. The corresponding base datasets, in the same row order, are required.

To use them, copy each `generated/` folder into its prepared dataset directory; do not mix
its files with another workload. The organizer keeps the files but may still run its
relative-contrast and HNSW sanity checks. Docker images exclude these workload files.

```bash
cd data/workloads && sha256sum -c SHA256SUMS
```

GloVe vectors are available under the [PDDL](https://nlp.stanford.edu/projects/glove/). The
[DEEP source](https://research.yandex.com/blog/benchmarks-for-billion-scale-similarity-search)
does not state redistribution terms on its dataset page; check them before publication.
