"""Generate testing workloads of controlled hardness (easy, medium, hard, veryhard) with hephaestus.
Two harder optional bands are commented out in EXTREME_BANDS.

Hardness is the relative contrast (RC) of a query: the mean distance from the query to the base
vectors, divided by the distance to its RC_K-th nearest neighbour. Lower RC means harder, and 1
is the hardest possible (the RC_K-th neighbour as far as the average base vector). The first
three workloads are bands of percentiles of the RC of the dataset's default testing queries
(HARDNESS_PERCENTILES), so "hard" means "as hard as the official queries between the 5th and
15th percentile". The bands do not overlap, however narrow the dataset's RC range is. On a narrow
range (GLOVE1M's official queries: RC 1.179 for the hardest, 1.207 at the median and 1.224 at the
95th percentile), "hard" is barely harder than "easy", so
"veryhard" is harder than the official queries: its band is VERY_HARD_EXCESS of the RC excess
over 1 of their 1st percentile, below all but a few of them. The optional "veryveryhard" and
"veryveryveryhard" are the next bands down (EXTREME_BANDS).

Each query starts from an official testing query, and hephaestus moves it by gradient steps on
its RC, computed against all the base vectors, until its RC is in the band. The start is, of
STARTS random official queries outside the band, the one whose RC is closest to it; if MAX_ITER
steps do not reach the band, the query starts again from new candidates, up to ATTEMPTS times.
(hephaestus's own start, a random base vector, leaves many queries on top of that vector, and
from it an easy band is often out of reach.) So the generated queries stay in the distribution
of the official ones, none is a copy of one, and only their hardness differs. For inner product,
a generated query keeps its start's norm, which changes no neighbour.

The workloads are testing workloads only: methods learn and tune on the default workload, and
are tested on each hardness. For a dataset and every workload, generate_workloads writes
NUM_QUERIES queries and their exact ground truth (GT_K neighbours, ids and distances) next to
the original files, in <DATA_DIR>/<dataset>/generated/:

    rc_targets.txt                                         RC band of each workload
    query.<workload>.fvecs                                 queries
    query.<workload>.rc.txt                                achieved RC of each query
    <l2.|innprod.>query.<workload>.groundtruth.k5000.ivecs ground-truth ids
    <l2.|innprod.>query.<workload>.groundtruth.k5000.fvecs ground-truth distances
    sanity_hnsw.txt                                        the sanity check
    query.default.rc.txt                                   RC of every default testing query, one per row

ENDORDataLoader (src/endor/endor_dataloader.hpp) reads them as "testing-easy", "testing-medium",
"testing-hard" and "testing-veryhard". Files
already there are kept, so a rerun resumes: it generates only the workloads whose queries are
missing, and their ground truth, and redoes the sanity check if it does not cover every workload.
(Each workload's queries have their own seeds, and the bands of the earlier ones stay the same.)

Sanity check: an in-memory HNSW index with the benchmark's parameters
(experiments/endor.conf) searches the generated queries. For each query it counts the distance
computations of the smallest efSearch (doubling from SANITY_K up to HNSW_EF_SEARCH) whose
recall@SANITY_K reaches SANITY_RECALL. Easy queries should need the fewest and hard ones the
most, roughly, in the mean and the median (not query by query). For reference, it reports the
same for the official queries in each workload's RC band (the bands below the official queries have
few or none).

dataset_organizer.py runs generate_workloads for the datasets of its WORKLOAD_DATASETS, once
their ground truth is there, so one run of it prepares everything:
    python scripts/dataset_organizer.py [DATASET ...]
hephaestus is installed as requirements.txt says.
"""

import os
from concurrent.futures import ThreadPoolExecutor

import faiss
import hephaestus
import jax.numpy as jnp
import numpy as np

# ---------------------------------------------------------------- settings
# Workloads, from the easiest to the hardest: the band of percentiles of the default testing
# queries' RC that each one targets, then veryhard's band, RC 1 + VERY_HARD_EXCESS * (p1 - 1),
# with p1 the 1st percentile of the default testing queries' RC. Measured on 40 queries per band
# (recall 0.95 at k=10 on the benchmark's Faiss HNSW and IVF): at (0.70, 0.80), DEEP10M's
# queries (RC 1.40-1.46) need 6x hard's median HNSW distance computations and 4x its nprobe,
# GLOVE1M's (RC 1.13-1.15) about 2x its HNSW work (its IVF needs every list already for hard),
# and every query reaches the band. Lower bands are out of GLOVE1M's reach (its queries stop at
# RC 1.146), and on DEEP10M too hard for the index: at (0.45, 0.55), 10% of the queries cannot
# reach recall 0.95 by efSearch 5000, at (0.20, 0.30), 82% (against 2.5% here).
# veryveryhard and veryveryveryhard are the next bands down, (0.60, 0.70) and (0.50, 0.60). GLOVE1M's
# stop at RC 1.146 was MAX_ITER's: on four of its queries pushed toward RC 1.09-1.11, 200 steps ended
# at RC 1.141-1.155 and 1000 steps at 1.117-1.131 (a three times larger step size did no better), so
# the harder bands get more gradient steps per attempt.
HARDNESS_PERCENTILES = {"easy": (85, 95), "medium": (45, 55), "hard": (5, 15)}
VERY_HARD_EXCESS = (0.70, 0.80)
# The bands below the official queries, from the easiest: RC 1 + (low, high) * (p1 - 1), and the most
# hephaestus steps per attempt. A harder workload is one more line here.
EXTREME_BANDS = {
    "veryhard": (VERY_HARD_EXCESS, 200),
    # "veryveryhard": ((0.60, 0.70), 1000),
    # "veryveryveryhard": ((0.50, 0.60), 3000),
}

NUM_QUERIES = 1000        # testing queries per workload
RC_K = 10                 # k of the relative contrast
RC_SAMPLE_QUERIES = 1000  # the first default testing queries, which set the RC bands
STARTS = 5                # candidate official queries per start
MAX_ITER = 200            # hephaestus gradient steps per attempt, at most (EXTREME_BANDS sets its own)
ATTEMPTS = 3              # starts per query, at most
# hephaestus gradient step size, as a fraction of the base vectors' root-mean-square coordinate.
# (Its default, 1.0, suits pixel values; on unit-scale vectors the first step throws the query
# far from all the data, where every RC is about 1.)
LEARNING_RATE = 0.1
SEED = 42
GT_K = 5000               # ground-truth depth, as for the default queries
# Queries generated at once, in threads; each holds a few temporary arrays the size of the base.
WORKERS = 6
FAISS_THREADS = int(os.environ.get("ENDOR_DATA_THREADS", "128"))  # ground truth and the sanity check

# Sanity check: the shared HNSW index's parameters (experiments/endor.conf), k and recall.
HNSW_M = 64
HNSW_EF_CONSTRUCTION = 500
HNSW_EF_SEARCH = 5000
SANITY_K = 10
SANITY_RECALL = 0.95
SANITY_SLACK = 0.05  # "roughly": from one workload to the next, a mean or median may drop 5%


# ---------------------------------------------------------------- helpers
def read_fvecs(path):
    dim = int(np.fromfile(path, dtype=np.int32, count=1)[0])
    rows = np.fromfile(path, dtype=np.float32).reshape(-1, dim + 1)
    return np.ascontiguousarray(rows[:, 1:])


def write_vecs(path, vectors, dtype):
    # Through a temporary file, so a stopped run never leaves a partial file.
    vectors = np.ascontiguousarray(vectors, dtype=dtype)
    rows = np.empty((vectors.shape[0], vectors.shape[1] + 1), dtype=np.int32)
    rows[:, 0] = vectors.shape[1]
    rows[:, 1:] = vectors.view(np.int32)
    rows.tofile(path + ".tmp")
    os.replace(path + ".tmp", path)


def hnsw_distances(index, query, neighbours):
    """Distance computations of the smallest efSearch whose recall@SANITY_K reaches
    SANITY_RECALL (or of HNSW_EF_SEARCH, if none does), and whether it reached it."""
    ef = SANITY_K
    while True:
        index.hnsw.efSearch = min(ef, HNSW_EF_SEARCH)
        faiss.cvar.hnsw_stats.reset()
        _, ids = index.search(query[None], SANITY_K)
        reached = len(np.intersect1d(ids[0], neighbours)) >= SANITY_RECALL * SANITY_K
        if reached or ef >= HNSW_EF_SEARCH:
            return faiss.cvar.hnsw_stats.ndis, reached
        ef *= 2


def roughly_increasing(values):
    """Ends higher than it starts, and no step drops by more than SANITY_SLACK."""
    return values[-1] > values[0] and all(b >= (1 - SANITY_SLACK) * a for a, b in zip(values, values[1:]))


def sanity_covers(path, workloads):
    """Whether the sanity check file at path exists and reports every generated workload."""
    if not os.path.exists(path):
        return False
    with open(path) as f:
        text = f.read()
    return all(f"generated {workload} (" in text for workload in workloads)


def sanity_check(base, metric, out_dir, generated, official):
    """Writes sanity_hnsw.txt: the HNSW distance computations of each generated workload, and,
    for reference, of the official queries in each workload's RC band. generated and official
    are {workload: (queries, ground-truth ids)}."""
    index = faiss.IndexHNSWFlat(base.shape[1], HNSW_M,
                                faiss.METRIC_L2 if metric == "L2" else faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
    index.add(base)
    faiss.omp_set_num_threads(1)  # one query at a time, so the counter is that query's
    lines, means, medians = [], [], []
    for source, workloads in (("generated", generated), ("official", official)):
        for workload, (queries, truth) in workloads.items():
            if len(queries) == 0:  # the EXTREME_BANDS are below (almost) every official query
                lines.append(f"{source} {workload} (0 queries)")
                continue
            counts, reached = zip(*(hnsw_distances(index, q, t[:SANITY_K]) for q, t in zip(queries, truth)))
            if source == "generated":
                means.append(np.mean(counts))
                medians.append(np.median(counts))
            lines.append(f"{source} {workload} ({len(queries)} queries): mean {np.mean(counts):.0f}, median "
                         f"{np.median(counts):.0f} distance computations; {100 * np.mean(reached):.1f}% reach "
                         f"recall {SANITY_RECALL} by efSearch {HNSW_EF_SEARCH}")
    faiss.omp_set_num_threads(FAISS_THREADS)
    ordered = roughly_increasing(means) and roughly_increasing(medians)
    span = f"from {next(iter(generated))} to {list(generated)[-1]}"
    lines.append((f"PASS: the generated workloads' mean and median grow {span}" if ordered else
                  f"FAIL: the generated workloads' mean or median does not grow {span}") +
                 f" (HNSW M={HNSW_M}, efConstruction={HNSW_EF_CONSTRUCTION}, k={SANITY_K}, "
                 f"slack {100 * SANITY_SLACK:.0f}%)")
    with open(os.path.join(out_dir, "sanity_hnsw.txt"), "w") as f:
        f.writelines(line + "\n" for line in lines)
    for line in lines:
        print(f"   {line}")


# ---------------------------------------------------------------- default queries' RC
def write_default_rc(dataset, base_path, metric, testing_path):
    """Writes generated/query.default.rc.txt: the RC of every row of the default testing file, one
    line per row, as generate_workloads computes the RC that sets its bands (so the default
    workload can be placed on an RC axis next to the generated ones). Kept if already there."""
    out_dir = os.path.join(os.path.dirname(base_path), "generated")
    path = os.path.join(out_dir, "query.default.rc.txt")
    if os.path.exists(path):
        print(f">> {dataset}: keeping {path}")
        return
    os.makedirs(out_dir, exist_ok=True)
    base = read_fvecs(base_path)
    squared_norms = np.einsum("ij,ij->i", base, base)
    if metric == "L2":
        distance, scale = hephaestus.Euclidean(), 1.0
    else:
        distance, scale = hephaestus.Angular(), float(np.sqrt(squared_norms.max()))
    data = jnp.array(base if scale == 1.0 else base / scale)
    del base
    queries = read_fvecs(testing_path)
    print(f">> {dataset}: RC of the {len(queries)} rows of {os.path.basename(testing_path)}")
    with ThreadPoolExecutor(WORKERS) as pool:
        rc = list(pool.map(lambda q: float(hephaestus.relative_contrast(distance.fixup_point(jnp.array(q)), data, RC_K, distance)), queries))
    np.savetxt(path + ".tmp", np.array(rc), fmt="%.6f")
    os.replace(path + ".tmp", path)
    print(f">> {dataset}: wrote {path}")


# ---------------------------------------------------------------- workloads
def generate_workloads(dataset, base_path, metric, testing_path, testing_groundtruth_path):
    """Writes the dataset's workloads, their ground truth and the sanity check in generated/, next
    to base_path; files already there are kept. metric is "L2" or "inner-product", and
    testing_groundtruth_path the ids of the testing queries' nearest neighbours (.ivecs)."""
    faiss.omp_set_num_threads(FAISS_THREADS)
    pool = ThreadPoolExecutor(WORKERS)
    testing_file = os.path.basename(testing_path)
    out_dir = os.path.join(os.path.dirname(base_path), "generated")
    os.makedirs(out_dir, exist_ok=True)
    print(f">> {dataset}: loading {os.path.basename(base_path)}")
    base = read_fvecs(base_path)
    squared_norms = np.einsum("ij,ij->i", base, base)

    # hephaestus offers Euclidean distance, and Angular distance (1 - <q, x> with unit-norm q).
    # Angular ranks base vectors like inner product, and is a valid (non-negative) distance while
    # the base vectors have norm at most 1. So for inner product, the generator gets the base
    # vectors divided by their largest norm, which keeps every query's neighbours; the ground
    # truth uses the original ones.
    if metric == "L2":
        distance, gt_prefix, scale = hephaestus.Euclidean(), "l2.", 1.0
    else:
        distance, gt_prefix, scale = hephaestus.Angular(), "innprod.", float(np.sqrt(squared_norms.max()))
    learning_rate = LEARNING_RATE * float(np.sqrt(squared_norms.mean() / base.shape[1])) / scale
    data = jnp.array(base if scale == 1.0 else base / scale)  # the only JAX copy, shared by all

    def relative_contrast(q):
        return float(hephaestus.relative_contrast(q, data, RC_K, distance))

    def generate(seed, band, max_iter):
        """One query whose RC is in the band (unless no attempt reaches it), and its RC."""
        rng = np.random.default_rng(seed)
        for _ in range(ATTEMPTS):
            rows = rng.choice(len(official), STARTS, replace=False)
            gaps = [max(band[0] - r, r - band[1]) for r in
                    (relative_contrast(distance.fixup_point(jnp.array(official[row]))) for row in rows)]
            if max(gaps) <= 0:
                continue  # all candidates are in the band: the query would be a copy of one
            start = official[rows[int(np.argmin([gap if gap > 0 else np.inf for gap in gaps]))]]
            generator = hephaestus.HephaestusGradient(distance, hephaestus.relative_contrast,
                                                      learning_rate=learning_rate, max_iter=max_iter)
            generator.data = data  # what fit() sets, without copying the base vectors
            q = generator.generate(RC_K, band[0], band[1], start=jnp.array(start))
            rc = relative_contrast(q)
            if band[0] <= rc <= band[1]:
                break
        if metric != "L2":
            q = q * np.linalg.norm(start)  # hephaestus's Angular queries have norm 1
        return np.asarray(q, dtype=np.float32), rc

    # RC bands: percentiles of the RC of the default testing queries.
    official = read_fvecs(testing_path)
    default_rc = list(pool.map(lambda q: relative_contrast(distance.fixup_point(jnp.array(q))),
                               official[:RC_SAMPLE_QUERIES]))
    bands = {workload: (float(np.percentile(default_rc, low)), float(np.percentile(default_rc, high)))
             for workload, (low, high) in HARDNESS_PERCENTILES.items()}
    p1 = float(np.percentile(default_rc, 1))
    for workload, ((low, high), _) in EXTREME_BANDS.items():
        bands[workload] = (1 + low * (p1 - 1), 1 + high * (p1 - 1))
    with open(os.path.join(out_dir, "rc_targets.txt"), "w") as f:
        for workload, band in bands.items():
            source = (f"percentiles {HARDNESS_PERCENTILES[workload]}" if workload in HARDNESS_PERCENTILES else
                      f"1 + {EXTREME_BANDS[workload][0]} * (p1 - 1), p1 = {p1:.6f} the 1st percentile")
            line = f"{workload} {band[0]:.6f} {band[1]:.6f} ({source} of {len(default_rc)} {testing_file} queries)"
            print(f">> {dataset}: {line}")
            f.write(line + "\n")

    # Generate the queries; query i of the w-th workload has seed SEED + 10000 w + i.
    for w, (workload, band) in enumerate(bands.items()):
        name = f"query.{workload}"
        if os.path.exists(os.path.join(out_dir, f"{name}.fvecs")):
            print(f">> {dataset}: keeping {name}")
            continue
        max_iter = EXTREME_BANDS[workload][1] if workload in EXTREME_BANDS else MAX_ITER
        print(f">> {dataset}: generating {NUM_QUERIES} {workload} queries ({max_iter} steps per attempt at most)")
        queries, rc = [], []
        for i, (q, r) in enumerate(pool.map(lambda i: generate(SEED + 10000 * w + i, band, max_iter), range(NUM_QUERIES))):
            queries.append(q)
            rc.append(r)
            if (i + 1) % 100 == 0:
                print(f"   {i + 1}/{NUM_QUERIES}")
        rc = np.array(rc)
        in_band = np.mean((rc >= band[0]) & (rc <= band[1]))
        print(f">> {dataset}: {workload}: median RC {np.median(rc):.4f}, {100 * in_band:.1f}% in the band")
        np.savetxt(os.path.join(out_dir, f"{name}.rc.txt"), rc, fmt="%.6f")
        write_vecs(os.path.join(out_dir, f"{name}.fvecs"), np.stack(queries), np.float32)
    del data

    # Exact ground truth of every generated query set, as for the default queries: squared L2
    # distances (ascending) or inner products (descending).
    print(f">> {dataset}: computing ground truth (k={GT_K})")
    index = faiss.IndexFlatL2(base.shape[1]) if metric == "L2" else faiss.IndexFlatIP(base.shape[1])
    index.add(base)
    for workload in bands:
        name = f"query.{workload}"
        ids_path = os.path.join(out_dir, f"{gt_prefix}{name}.groundtruth.k{GT_K}.ivecs")
        distances_path = os.path.join(out_dir, f"{gt_prefix}{name}.groundtruth.k{GT_K}.fvecs")
        if os.path.exists(ids_path) and os.path.exists(distances_path):
            continue
        distances, ids = index.search(read_fvecs(os.path.join(out_dir, f"{name}.fvecs")), GT_K)
        write_vecs(distances_path, distances, np.float32)
        write_vecs(ids_path, ids, np.int32)
    del index

    if not sanity_covers(os.path.join(out_dir, "sanity_hnsw.txt"), bands):
        print(f">> {dataset}: sanity check with HNSW")
        generated = {workload: (read_fvecs(os.path.join(out_dir, f"query.{workload}.fvecs")),
                                read_fvecs(os.path.join(out_dir, f"{gt_prefix}query.{workload}.groundtruth.k{GT_K}.ivecs")).view(np.int32))
                     for workload in bands}
        # The official queries that set the bands, and their ground truth.
        truth = read_fvecs(testing_groundtruth_path).view(np.int32)
        rc = np.array(default_rc)
        official_in_band = {workload: (rc >= low) & (rc <= high) for workload, (low, high) in bands.items()}
        official_sets = {workload: (official[:len(rc)][rows], truth[:len(rc)][rows])
                         for workload, rows in official_in_band.items()}
        sanity_check(base, metric, out_dir, generated, official_sets)
    del base
    pool.shutdown()
    write_default_rc(dataset, base_path, metric, testing_path)
    print(f">> {dataset}: done, files in {out_dir}")
