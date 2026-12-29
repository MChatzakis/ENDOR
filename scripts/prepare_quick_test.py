"""Prepare the small real GloVe dataset used only by experiments/quick-test.sh.

Reads the bundled subset of Stanford's 100-dimensional Twitter GloVe vectors and
selects a base and disjoint queries. A different text file can be supplied instead.
"""
import gzip
import hashlib
import json
from pathlib import Path
import sys

import faiss
import numpy as np

DEFAULT_SOURCE = Path(__file__).resolve().parents[1] / "data/quick-test/glove.twitter.27B.100d.first11000.txt.gz"
DEFAULT_SHA256 = "73525bb0108c320735e0ed8ee9571d8e2993d3e7ab2d1397c04c472fcce70370"
DIMENSION = 100
BASE_COUNT = 10000
SPLITS = [("learn", "80K", 128), ("tuning", "1K", 128), ("validation", "1K", 16), ("query", "10K", 16)]
GROUNDTRUTH_DEPTH = 5000
THREADS = 4

if len(sys.argv) not in (2, 3):
    sys.exit("Usage: python scripts/prepare_quick_test.py DATA_DIR [GLOVE_TEXT_FILE]")
root = Path(sys.argv[1]) / "GLOVE10K"
root.mkdir(parents=True, exist_ok=True)
needed = BASE_COUNT + sum(count for _, _, count in SPLITS)
source = Path(sys.argv[2]) if len(sys.argv) == 3 else DEFAULT_SOURCE
if len(sys.argv) == 2:
    with source.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != DEFAULT_SHA256:
        sys.exit(f"Bundled GloVe data failed its SHA-256 check: {source}")
if source.suffix == ".gz":
    stream = gzip.open(source, "rt", encoding="utf-8")
else:
    stream = source.open(encoding="utf-8")

# Keep unique vectors, so that the base and all query splits are disjoint by value.
vectors = []
seen = set()
with stream:
    for line in stream:
        fields = line.rstrip().split()
        if len(fields) != DIMENSION + 1:
            continue
        try:
            vector = np.asarray(fields[1:], dtype=np.float32)
        except ValueError:
            continue
        identity = vector.tobytes()
        if not np.all(np.isfinite(vector)) or identity in seen:
            continue
        seen.add(identity)
        vectors.append(vector)
        if len(vectors) == needed:
            break
if len(vectors) != needed:
    sys.exit(f"Expected {needed} distinct GloVe vectors, found {len(vectors)} in {source}")
vectors = np.stack(vectors)
base = np.ascontiguousarray(vectors[:BASE_COUNT])
faiss.omp_set_num_threads(THREADS)
index = faiss.IndexFlatIP(DIMENSION)
index.add(base)

# ENDOR's fvecs/ivecs rows each start with an int32 dimension.
with (root / "base.10K.fvecs").open("wb") as out:
    for row in base:
        np.array([DIMENSION], dtype=np.int32).tofile(out)
        row.tofile(out)
start = BASE_COUNT
for stem, size, count in SPLITS:
    queries = np.ascontiguousarray(vectors[start:start + count])
    start += count
    scores, ids = index.search(queries, GROUNDTRUTH_DEPTH)
    with (root / f"{stem}.{size}.fvecs").open("wb") as out:
        for row in queries:
            np.array([DIMENSION], dtype=np.int32).tofile(out)
            row.tofile(out)
    for extension, rows in (("ivecs", ids.astype(np.int32)), ("fvecs", scores)):
        with (root / f"innprod.{stem}.groundtruth.{size}.k5000.{extension}").open("wb") as out:
            for row in rows:
                np.array([GROUNDTRUTH_DEPTH], dtype=np.int32).tofile(out)
                row.tofile(out)
manifest = {"source": str(source), "dimension": DIMENSION, "base_vectors": BASE_COUNT, "query_counts": {stem: count for stem, _, count in SPLITS}, "vectors_sha256": hashlib.sha256(vectors.tobytes()).hexdigest()}
(root / "quick-test.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(f"Prepared {BASE_COUNT} base vectors and {needed - BASE_COUNT} disjoint queries in {root}")
