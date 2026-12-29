# DR-Bench: LIRA

## Endor runner

```bash
bash experiments/build_endor.sh experiments/endor.conf LIRA
bash experiments/run_endor.sh experiments/endor.conf LIRA
```

The runner trains LIRA itself, in C++ (`endor_lira_train.hpp`, with libtorch). Once for every k,
k-means on a seeded sample of `LIRA_BASE_FRACTION` of the base vectors (1%, as
`LIRA_largescale.py`; at least `IVF_NLIST` vectors) builds the partitions. Per k, the MLP trains
on the learning queries (`LEARNING_QUERIES[LIRA]`), then gives the partitions their learned
redundancy. `LIRA_EPOCHS` controls the MLP training duration. Native search uses flat inner indexes, preserving every raw
base vector and global row ID; it verifies complete base coverage on loading.

It sweeps probability thresholds on tuning queries and selects the least
mean distance work meeting each tuning target (`TUNING_TARGET_RECALLS` with `TARGET_RECALLS`, in
`tuned_targets.csv`); the evaluated targets search with theirs. The thresholds are dense above
0.99, where large k drops from recall 0.5 to 0, so that the lowest tuning targets have settings. The -1 endpoint searches all
partitions, even if a probability underflows to zero. Work includes the centroid
distances and redundant-vector comparisons; results are deduplicated by global
ID. Validation and testing queries are only searched, after tuning. Models and sweeps are rebuilt for every invocation
under the common work directory with recorded preparation times.

Builds link the shared Faiss (1.15, `src/commons/faiss`) and libtorch, PyTorch's C++ library,
from the CPU-only PyTorch environment shared with Quake and PCE-IVFPQ (`build/venvs/torch`,
created by the build). The runner needs no Python; the Python requirements in upstream's README
below are not needed.

## How it differs from upstream

Upstream LIRA never runs a query from start to finish: `get_cmp_recall` searches every partition
for every query, `query_tuning` then derives recall and distance counts per probing threshold
from those results, and the probing model runs in one batch over all queries. Here LIRA's
offline steps run in C++ before the search (`endor_lira_train.hpp`) and each query runs online
in C++ (`src/lira.h`): distances to the centroids, the probing MLP, a search of every partition whose
probability exceeds the threshold with its inner faiss index, and a merge of the per-partition
top-k into the global top-k. A query with no partition above the threshold returns no results.
`IVF_NPROBE` does not bound it: with a low threshold it can probe all `IVF_NLIST` partitions,
which together hold each base vector twice (its nearest partition and one redundant one), and
every distance it computes is counted.

`endor_lira_train.hpp` follows `LIRA_largescale.py`'s pipeline:

- sample the base set (seed 43) and run k-means on it;
- train the probing MLP on the learning queries. The label is the set of partitions holding a
  query's k nearest neighbours, from its ground truth; the input is the standardised Euclidean
  distances to the centroids, plus the query;
- assign every base vector to its nearest centroid, and add one redundant partition chosen by
  the model;
- build one flat inner index per partition.

The model directory holds the centroids, scaler, MLP weights, partition ids and inner indexes.
`meta.txt`, written last, marks it complete.

Until 2026-11-16 a Python script, `lira_e2e.py`, ran these steps in subprocesses, with
faiss-cpu 1.9.0, scikit-learn and PyTorch. The C++ port repeats its operations (numpy's random
sample and float32 distances, scikit-learn's StandardScaler, the model's initial weights and
PyTorch's Adam step and BLAS) and, given the same k-means, writes the same model files, bit for
bit. The k-means itself now runs on the shared Faiss 1.15, where the script ran faiss-cpu 1.9.0
with its own BLAS; their distances can differ in the last bit. On samples of up to 10K vectors
(the 1M-vector datasets) the comparisons found identical partitions. On a 100K-vector sample
(the 10M-vector datasets) a near tie resolved differently after five identical iterations, and
about 1% of the centroid values ended up slightly different.

Differences from `LIRA_largescale.py`:
- **Training queries:** the MLP trains on the benchmark's learning queries, labelled from their
  exact ground truth. Upstream trains it on the base sample, labelled with each sample
  vector's kNN within the sample (itself included). k-means still uses the base sample.
- **Metric:** it is honoured. With inner product, the inner indexes use it, and the labels come
  from inner-product ground truth. Upstream always uses L2 there, because `cfg.dis_metric` is
  never passed on.
- **Labels and redundancy:** computed with array operations instead of per-vector loops, with
  the same results. Only the large-scale rule (`n_mul=2`) is implemented. Upstream's quirk of
  fitting a fresh scaler on each 1M-vector batch in the redundancy step is kept.
- **No monitoring or sweep:** test queries aren't evaluated during training; the Endor runner
  sweeps thresholds on tuning queries instead.

None of the upstream files the README below names is kept; all are in the upstream repository at
the commit in [LIRA.upstream.json](../../../docs/method_repo_changes/LIRA.upstream.json).
`endor_lira_train.hpp` ports `model_probing.py` and `utils.py` (also in this repository's history,
at commit 34166b39, until when they were kept), and `LIRA_largescale.py`, which `src/lira.h`
ports too.

---

# :sunny: [WWW'2025] LIRA
[![DOI](https://zenodo.org/badge/919929907.svg)](https://doi.org/10.5281/zenodo.14836338)


This is an official implementation of the paper: [**LIRA: A Learning-based Query-aware Partition Framework for Large-scale ANN Search**](https://arxiv.org/abs/2503.23409).

To enhance search efficiency of approximate nearest neighbor (ANN), a set of partition-based methods are proposed to narrow down the search space by merely probing partial partitions. However, they have two common unsolved issues. First, partition probing with distance ranks in the query phase is a widely adopted strategy in existing studies such as IVF, which will inevitably probe the partitions that are irrelevant to the query results since the data distribution is not considered in this strategy. Second, all the partition-based indexes have the boundary problem that separates the kNN of a query to multiple partitions and produces a long-tailed kNN distribution, which degrades the optimal nprobe and the search efficiency. To deal with these problems, we propose a LearnIng-based queRy-aware pArtition framework, called LIRA. 


## :white_check_mark: Framework Overview

### Movitation
<img src="https://raw.githubusercontent.com/SimoneZeng/LIRA-ANN-search/7beeee52d5b9a880f443876e24563713146ef581/figs/motivation.png" height="200" alt="Sample Image">

The inverted file (IVF) index builds clusters with the K-Means algorithm and then searches in fixed 𝑛𝑝𝑟𝑜𝑏𝑒 nearest partitions according to the distance rank between a query and the cluster centroids. We find two limitations in partition-based ANN search. (1) Partition pruning with the distance rank to partition centroids wastes 𝑛𝑝𝑟𝑜𝑏𝑒. (2) Hard partitioning cannot inherently achieve low 𝑛𝑝𝑟𝑜𝑏𝑒 due to the long-tailed distribution of 𝑘NN.

Hence, we improve the performance of partition-based ANN search from two aspects, query process and index construction. (1) A meta index that directly probes the 𝑘NN partitions is required. (2) Redundant partitioning is required to mitigate the long-tailed 𝑘NN distribution and further reduce 𝑛𝑝𝑟𝑜𝑏𝑒.

### Partition construction and index building

![Sample Image](https://raw.githubusercontent.com/SimoneZeng/LIRA-ANN-search/7beeee52d5b9a880f443876e24563713146ef581/figs/framework.png)

The workflow of LIRA can be divided into two distinct processes: the construction of redundant partitions and the top-k retrieval for queries.
Here, we illustrate the framework of the redundant partition construction through a toy example with 5 partitions.
After initializing the B partitions with the vanilla K-Means algorithm (LEFT), LIRA targets training a probing model (MIDDLE) to serve as the meta index (i.e., the probing model decides the partitions to probe for each query individually) and then refining the initial partition by learning-based redundancy (RIGHT) with the same probing model. We construct internal indexes for each partition individually after the redundant partitions are built.


## :bar_chart: Main Result
<img src="https://raw.githubusercontent.com/SimoneZeng/LIRA-ANN-search/7beeee52d5b9a880f443876e24563713146ef581/figs/result_small_scale.png" width="300" alt="Sample Image">

The results in Figs. 7 and 8 show that LIRA consistently reduces the latency and the query fan-out (i.e., nprobe) up to 30%. 
Please refer to more experiments results and detailed descriptions in the paper.


## :computer: Get Start

### Code Description
There are 6 files/folders in the source.
- `LIRA_smallscale.py`: The main python file for small-scale datasets with the probing model learning, learning-based redundancy and testing of query process. For the probing model is trained with the full dataset and the partitions are refined by few redundancy.
- `LIRA_largescale.py`: The main python file for large-scale datasets that is similar to `LIRA_smallscalre.py`, where the probing model is trained with a sampled dataset (i.e., 1% of the data for training) and the partitions are refined by a full redundancy (i.e., all data are duplicated once).
- `model_probing.py`: The probing model predicts the partitions to search for queries indivisually.
- `utils.py`: The basic functions to support LIRAs.
- `dataset`: The dataset folder where you can unzip the dataset files for testing.
- `log`: The logging of training process and query results.

The folders of `dataset` and `log` are empty when cloning this project. Please download datasets in the folder of `dataset`. The logging files and experiments results will be generated in the folder of `log`.


### Prerequisites

Please install
- Python 3.9
- Faiss 1.9.0

In experiments, we need Faiss that provides the distance computations count during search, thus the Faiss > 1.9.0 or Faiss < 1.5.2 (with Python==3.7) is required for correctly get `hnsw_stats.ndis`.

To install Faiss, please refer to https://github.com/facebookresearch/faiss/blob/main/INSTALL.md .



For Faiss 1.9.0
```
conda create -n lira39 python=3.9
conda activate lira39
conda install -c pytorch faiss-cpu=1.9.0
```


For Faiss 1.5.2
```
conda create -n Faiss1.5.2 python=3.7
conda activate Faiss1.5.2
conda install pytorch==1.12.1 cudatoolkit=11.3 faiss-cpu==1.5.2 -c pytorch
```


### Datasets


The datasets in experiments are available at the following links. 

Since the datasets exceeds GitHub's file size limit, we cannot provide the datasets in the opensource code unfortunately. The datasets are required to download on yourself.

https://github.com/erikbern/ann-benchmarks?tab=readme-ov-file

https://big-ann-benchmarks.com/neurips21.html



## Run

For training and evaluation, you can reproduce the experiment results as follows:
1. The config of dataset is set with SIFT dataset as default.
2. Run the codes for small-scale dataset.

```
cd ..
python LIRA_smallscale.py
```

## Citation
If you find this repository useful in your research, please cite the following paper for the paper in WWW'2025:

```
@inproceedings{10.1145/3696410.3714633,
author = {Zeng, Ximu and Deng, Liwei and Chen, Penghao and Chen, Xu and Su, Han and Zheng, Kai},
title = {LIRA: A Learning-based Query-aware Partition Framework for Large-scale ANN Search},
year = {2025},
isbn = {9798400712746},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
url = {https://doi.org/10.1145/3696410.3714633},
doi = {10.1145/3696410.3714633},
booktitle = {Proceedings of the ACM on Web Conference 2025},
pages = {2729–2741},
numpages = {13},
keywords = {approximate nearest neighbor search, learning-to-index, vector retrieval},
location = {Sydney NSW, Australia},
series = {WWW '25}
}
```


## Contact
If you have any problem, feel free to contact ximuzeng@std.uestc.edu.cn.





