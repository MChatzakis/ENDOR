# Quake in Endor

The static Endor adapter loads the shared IVF index and converts its lists into
Quake partitions, preserving every centroid, base vector and row ID. It uses
Quake's adaptive partition-scanning recall estimator on the common testing split.
No updates, maintenance workload or separate dataset protocol are involved.

Adaptive searches consider the `IVF_NPROBE` nearest partitions (all 1024 by default), the
ceiling of every IVF method, and APS decides how many of them to scan. The pinned
implementation instead considers `max(int(nlist * initial_search_fraction), 1)` of them when a
recall target is set (`initial_search_fraction=0.1`: 102 for nlist=1024), which would make
high targets unreachable for reasons other than APS. The adapter separates coarse selection
from scanning solely to count visited lists and vector comparisons; tests compare it with
native `QuakeIndex::search` run with `initial_search_fraction = nprobe / nlist`.

One upstream numerical bug is corrected: the L2 cap volume uses beta-function
argument `1 - (boundary_distance / radius)^2`, without the extra square root.
This correction does not calibrate APS to achieve each target exactly. The IP
estimator still uses the benchmark's maximum-norm lift for unnormalized vectors;
its known estimation limitations are documented in `docs/DESIGN.md`.

From the repository root:

```bash
bash experiments/build_endor.sh experiments/endor.conf Quake
bash experiments/run_endor.sh experiments/endor.conf Quake
```

The build command creates `build/venvs/torch` when needed and installs the pinned
CPU-only PyTorch requirements from `src/endor/torch-requirements-cpu.txt`; LIRA and PCE-IVFPQ
link the same libtorch. Set `TORCH_ENV_DIRECTORY` in a config copy to reuse an existing CPU environment.
The launcher also builds automatically. Paths, query counts, k values and recall
targets come from `experiments/endor.conf`.

`endor_quake_runner.cpp` reports common Endor metrics and preparation costs.
Distance counts include coarse selection and actual base-vector comparisons.
The full pipeline runs one method at a time; Quake
uses the same sequential launcher convention as the other methods.

The old comparison evaluator, sweep script and its separate evaluator tests have
been removed. `scripts/tests/run_endor_integration.sh` exercises the current path on a
small exact-ground-truth fixture, including shared-index reuse and fresh preparation.
