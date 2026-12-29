# DR-Bench: PCE-IVFPQ

Learned probing cardinality estimation ([Zheng et al., ICDE 2023](https://doi.org/10.1109/ICDE55515.2023.00246)).
Before a query scans anything, PCE-Net predicts how many of its nearest lists hold all its k
nearest neighbours, from the query, k and its distances to the nearest centroids. The search
scans that many lists times a scaling factor, which is tuned per recall target.

## Endor runner

```bash
bash experiments/build_endor.sh experiments/endor.conf PCE-IVFPQ
bash experiments/run_endor.sh experiments/endor.conf PCE-IVFPQ
```

The build links libtorch, PyTorch's C++ library, from the CPU-only PyTorch environment it
shares with Quake (`build/venvs/torch`, created by the build). The runner needs no Python.

The runner (`endor_pce_ivfpq_runner.cpp`, with `endor_pce.hpp`) works on the shared IVF index,
in these steps (all but the search are rebuilt in this invocation's work directory):

1. **Training rows**, in C++: one per learning query (`LEARNING_QUERIES[PCE-IVFPQ]`, 80K), with a
   k drawn uniformly from 1 to the largest k of the run, the 28 distance features, the query,
   and the label: the fewest nearest lists that hold all its k nearest neighbours, from its
   ground truth.
2. **PCE-Net**, in C++ with libtorch (`endor_pce_train.hpp`): the authors' model
   (`ProbeEstimator`) and trainer (`nprobe_estimator/trainer.py`), ported operation by operation,
   with the settings of their `run.py`: Adam with learning rate 0.005 and weight decay 0.001,
   halved every 20 epochs, batches of 128, up to 500 epochs, and early stopping after 30 epochs
   without improvement on 10% of the rows held out. The loss is theirs (`utils.our_loss`):
   absolute error, weighted 0.4 above the label and 0.6 below. One model serves every k, which is
   one of its inputs. The trainer writes the weights and the input normalization for the search.
   Until 2026-11-16 a Python script, `endor_train.py`, ran the authors' code in PyTorch in a
   subprocess. Given the same rows, the port writes the same files as that script did with
   PyTorch 2.10.0, bit for bit: it repeats numpy's random permutation and float32 statistics, and
   PyTorch's random draws, layers, optimizer step and BLAS (MKL).
3. **Tuning**, for every k: the scaling factor, from `PCE_FACTOR_FIRST` to `PCE_FACTOR_LAST` in
   steps of `PCE_FACTOR_STEP` (0.2 to 6 in steps of 0.025, wider and finer than the authors' 0.4
   to 4.95 in steps of 0.05, from their SIFT1M experiment script), the smaller `PCE_LOW_FACTORS`
   (0.001 to 0.175, which bring predictions of up to a thousand lists down to one for the lowest
   targets), plus the nprobe cap, which scans every list. Every tuning target
   (`TUNING_TARGET_RECALLS` with `TARGET_RECALLS`, in `tuned_targets.csv`) takes the cheapest
   factor whose mean recall on the tuning queries reaches it.
4. **Search** of the validation and testing queries, one at a time, in C++: distances to the
   centroids, PCE-Net's forward pass, then a scan of ceil(max(1, prediction) x factor) lists, at
   most `IVF_NPROBE`, continued until the top-k is full (the authors' `IndexIVF.search`).

Result columns: `lists_scanned`, `predicted_nprobe` (PCE-Net's raw output) and `scaling_factor`.
Distance counts include the centroids.

## What is from the authors

The authors' archive (`HD-Learned_Index_part1of2`) held only part of their code, and the second
part was never provided. Endor kept PCE's Python code from it, unchanged, in `OurModel/` until
2026-11-16; once the C++ code had ported what the benchmark uses, nothing ran it, and it was
removed. It is in the repository's history, at commit 34166b39 under
`src/methods/PCE-IVFPQ/OurModel/` (see [PCE-IVFPQ.upstream.json](../../../docs/method_repo_changes/PCE-IVFPQ.upstream.json)):
- `endor_pce_train.hpp` ports PCE-Net (`nprobe_estimator/model/Nprobe_Estimator.py`), its trainer
  (`nprobe_estimator/trainer.py`, `data_loader.py`) and `utils.py` (the loss, normalization and
  seed);
- `endor_pce.hpp` follows their Python IVF-Flat and IVFPQ searches (`IndexIVF.py`, `IndexIVFPQ.py`
  with its `eval.py`), their data preparation (`nprobe_estimator/dataPreprocess.py`) and training
  script (`nprobe_estimator/run.py`).

Their SIFT1M experiment (its script, model and normalization) was removed; it is in the
repository's history, at commit e9aba407 under `HD-Learned_Index_part1of2/`.

## How it differs from the paper and the authors' code

- **Index.** The shared IVF-Flat index (k-means, as every IVF method here), not IVFPQ with
  HBK-means: HBK-means is not in the archive, and every IVF method searches the same index. This
  is the paper's PCE-IVF-Flat configuration. So there is no product quantization, and neither of
  its two query optimizations: LBS-Pruning skips vectors by the triangle inequality, which does
  not hold for inner product, and early termination applies to PQ distances.
  Both only save distance computations; neither changes which lists are scanned.
- **Training data.** The archive has no generator of training data, so `endor_pce.hpp` follows
  the paper: the label is the fewest nearest lists that hold all exact k nearest neighbours.
  The paper draws k from 1 to 100; here up to the largest k of the run (500), since the
  benchmark goes up to k = 500.
- **Model and training.** The authors' code, not the paper's description where they differ: the
  distance encoder is two fully connected layers on 28 features (the 20 nearest centroid
  distances and 8 ratios to the nearest), not four convolutions on nlist/4 distances; the k
  encoder's weights are not forced positive; the loss is absolute, not squared; the learning
  rate is 0.005 for up to 500 epochs, not 0.001 for 300.
- **Distances on inner product.** The authors use Euclidean distances to the centroids, as here on
  L2 datasets. On inner-product datasets the shared IVF ranks centroids by inner product, so the
  features use the lifted distance sqrt(|q|^2 + M^2 - 2 q.c), M the largest norm, which ranks
  them in the same order (as LAET's features do).
- **Sub-spaces of the query encoder.** The paper uses 8 on SIFT, DEEP and Text-to-Image.
  The encoder's layer sizes need sub-vectors of even length, so `PCE_SUBSPACES` (8) becomes the
  nearest count that divides the dimension into even sub-vectors of at least 4: 8 on DEEP,
  GIST, MS MARCO and caselaw, 10 on GloVe and Text-to-Image.
- **Cap.** The authors cap the scaled prediction at 255 lists of 1024; here the cap is the
  benchmark's `IVF_NPROBE`.
- **Held-out rows.** The trainer picks its best epoch on a validation file. Here that is 10% of
  the learning rows (`PCE_HOLDOUT`), never the benchmark's validation queries. An input with no
  variance in the training rows is normalized by 1 instead of dividing by 0.

The settings are `PCE_*` in `METHOD_SETTINGS` (`experiments/endor.conf`).
