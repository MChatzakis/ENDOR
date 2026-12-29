# PiP: Patience in Proximity

## Endor runner

```bash
bash experiments/build_endor.sh experiments/endor.conf PiP
bash experiments/run_endor.sh experiments/endor.conf PiP
```

The Endor runner uses the shared hnswlib graph and tunes efSearch (`PIP_EF_SEARCH`, raised to k and
at most the benchmark's `HNSW_EF_SEARCH`), saturation and patience on tuning queries, separately
for each k. It selects the least mean distance work meeting the mean recall of every tuning
target (`TUNING_TARGET_RECALLS` with `TARGET_RECALLS`, in `tuned_targets.csv`), then freezes the
settings of the evaluated targets for validation and testing. Small efSearch, patience and
saturation reach the lowest tuning targets. An ordinary HNSW candidate with disabled patience is
included at every efSearch. Unreachable targets are reported explicitly.

The finite grid and common outputs are documented in the root README.

## The method

PiP (Teofili and Lin, ECIR 2025) stops an HNSW search early once the result has stopped
changing. The search runs on the base layer as usual, with `efSearch` as the bound. After each
expanded node, it compares the current top-k with the top-k after the previous expansion. When
at least a fraction `saturation` of them are unchanged for `patience` consecutive expansions,
the search stops and returns the current top-k. PiP takes no recall target; `saturation`,
`patience` and `efSearch` set how early it stops.

The code is the PiP implementation in Ada-Ef's repository, the one Ada-Ef's paper compares
against. Its defaults are those of that repository's driver: `saturation=0.95`, `patience=30`,
`efSearch = 3k` (`2k` when k ≥ 1000).

## Origin and changes

The code is from [chaozhang-cs/hnsw-ada-ef](https://github.com/chaozhang-cs/hnsw-ada-ef), the
same commit as `src/methods/Ada-Ef` (see [PiP.upstream.json](../../../docs/method_repo_changes/PiP.upstream.json)). That repository is hnswlib
v0.8.0 plus Ada-Ef plus PiP. Only PiP is kept here:

- **`hnswlib/`** is stock hnswlib v0.8.0, plus PiP's two functions in `hnswalg.h`:
  `searchKnnWithPatienceInProximity` and `searchBaseLayerSTWithPatienceInProximity`. They are
  copied verbatim, apart from the counters below.
- **Removed:**
  - **Ada-Ef:** its headers (`adaptive_ef.h`, `distribution.h`, `sketch.h`), its search
    functions in `hnswalg.h`, the include in `hnswlib.h`, and debug prints in `space_ip.h`.
  - **The experiment driver** (`experiments_driver/`, which needs Eigen, Boost and HDF5) and
    its CMake build.
  - **Other material:** `benchmarking-darth/`, the Python bindings and packaging, tests,
    examples, `setup.sh`, and the repository's README and docs. These cover Ada-Ef and hnswlib,
    not PiP.
- **DR-Bench changes to hnswlib:**
  - **Counters:** PiP's search takes an optional `hnswlib::SearchStats` (distance
    computations, hops, and whether patience stopped it).
  - **Lock:** a lock around the level generator, which makes parallel index construction
    safe.
