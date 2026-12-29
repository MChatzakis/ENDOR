#!/usr/bin/env python3
"""Independently rescore saved IDs, check the common CSVs and summarise a run.

Usage: python scripts/tests/validate_endor_results.py DATA_DIR RESULT_DIR [--summary FILE]
Requires numpy; rescores in float64, independently of the C++ scorer, by each dataset's metric.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

# Every dataset, as in ENDORDataLoader's table (src/endor/endor_dataloader.hpp): the sizes in its base and
# testing file names, and its metric.
DATASETS = {
    "DEEP10M": ("10M", "10K", "L2"),
    "DEEP50M": ("50M", "10K", "L2"),
    "DEEP100M": ("100M", "10K", "L2"),
    "GIST1M": ("1M", "1K", "L2"),
    "GLOVE1M": ("1183514", "10K", "inner-product"),
    "GLOVE10K": ("10K", "10K", "inner-product"),
    "T2I10M": ("10M", "10K", "inner-product"),
    "T2I50M": ("50M", "10K", "inner-product"),
    "T2I100M": ("100M", "10K", "inner-product"),
    "UCASELAW7M": ("7M", "1K", "L2"),
    "MSMARCO8M": ("8841823", "6980", "inner-product"),
}
# Each split's default-workload file stem and size: <stem>.<size>.fvecs. Testing's size is the
# dataset's.
FILES = {"learning": ("learn", "80K"), "tuning": ("tuning", "1K"), "validation": ("validation", "1K"),
         "testing": ("query", None)}
# The distance RDE uses in place of a zero distance, as kZeroDistance in src/endor/endor.hpp.
ZERO_DISTANCE = 1e-10


def evaluation_splits(options):
    """The configured evaluation sets, skipping only absent generated workloads."""
    splits = ["validation-default"] if options["validation_queries"] > 0 else []
    root = Path(options["data_dir"]) / options["dataset"] / "generated"
    prefix = "innprod." if options["metric"] == "inner-product" else "l2."
    for workload in options["testing_workloads"]:
        if workload != "default":
            query = root / f"query.{workload}.fvecs"
            truth = root / f"{prefix}query.{workload}.groundtruth.k5000.ivecs"
            if not query.exists() and not truth.exists():
                continue
            assert query.exists() and truth.exists(), (query, truth)
        splits.append("testing-" + workload)
    return splits


def splitmix64(x):
    """ENDORDataLoader's splitmix64 in src/endor/endor_dataloader.hpp."""
    mask = (1 << 64) - 1
    x = (x + 0x9E3779B97F4A7C15) & mask
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    return x ^ (x >> 31)


def query_rows(split, available, count, excluded=()):
    """The file rows a run of `count` queries reads, as ENDORDataLoader::query_rows chooses them."""
    rows = sorted(set(range(available)) - set(excluded))
    if split.startswith("testing-"):
        rows.sort(key=splitmix64)
    return sorted(rows[:count])


def read_vecs(path, dtype):
    """All rows of an .fvecs/.ivecs file, memory-mapped."""
    raw = np.memmap(path, dtype=np.int32, mode="r")
    dimension = int(raw[0])
    assert dimension > 0 and raw.size % (dimension + 1) == 0, path
    raw = raw.reshape(-1, dimension + 1)
    assert np.all(raw[:, 0] == dimension), path
    return raw[:, 1:].view(dtype)


def largest_squared_norm(base):
    largest = 0.0
    for begin in range(0, len(base), 10000):
        block = np.asarray(base[begin:begin + 10000], dtype=np.float64)
        largest = max(largest, np.square(block).sum(axis=1).max())
    return largest


def distances(base, query, rows, max_norm2):
    """Sorted distances from the query to base rows, as ENDORScorer measures them: Euclidean, or
    on inner product (max_norm2 set) the MIPS-lifted sqrt(|q|^2 + M^2 - 2 q.x)."""
    vectors = np.asarray(base[rows], dtype=np.float64)
    if max_norm2 is None:
        return np.sort(np.sqrt(np.square(vectors - query).sum(axis=1)))
    return np.sort(np.sqrt(np.maximum(0, query @ query + max_norm2 - 2 * (vectors @ query))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    datasets = {}  # dataset -> (base, its largest squared norm, whether its metric is inner product)
    splits = {}  # (dataset, query type) -> (queries, ground truth)
    excluded_rows = {}
    summary = []
    # Result files are <method>/<dataset>/k<k>/<name>.csv.
    for path in sorted(args.result_dir.glob("*/*/k*/*.csv")):
        if path.stem.endswith(("_preparation", "_ids")):
            continue
        dataset = path.parent.parent.name
        base_size, testing_size, metric = DATASETS[dataset]
        root = args.data_dir / dataset
        if dataset not in datasets:
            base = read_vecs(root / f"base.{base_size}.fvecs", np.float32)
            datasets[dataset] = (base, largest_squared_norm(base), metric == "inner-product")
        base, max_norm2, inner_product = datasets[dataset]
        lift = max_norm2 if inner_product else None
        metadata = json.loads(path.with_suffix(".json").read_text())
        k, target, split = metadata["k"], metadata["target_recall"], metadata["split"]
        if (dataset, split) not in splits:
            split_name, workload = split.split("-", 1)
            stem, size = FILES[split_name]
            size = size or testing_size
            prefix = "innprod." if metric == "inner-product" else "l2."
            if workload == "default":
                query_path = root / f"{stem}.{size}.fvecs"
                truth_path = root / f"{prefix}{stem}.groundtruth.{size}.k5000.ivecs"
            else:
                query_path = root / "generated" / f"{stem}.{workload}.fvecs"
                truth_path = root / "generated" / f"{prefix}{stem}.{workload}.groundtruth.k5000.ivecs"
            queries = read_vecs(query_path, np.float32)
            splits[dataset, split] = queries, read_vecs(truth_path, np.int32)
            excluded = set()
            if split_name != "learning":
                wanted = {query.tobytes() for query in queries}
                overlap = set()
                for prep_split in ("learning", "tuning", "validation"):
                    if prep_split == split_name:
                        break
                    prep_stem, prep_size = FILES[prep_split]
                    for query in read_vecs(root / f"{prep_stem}.{prep_size}.fvecs", np.float32):
                        key = query.tobytes()
                        if key in wanted:
                            overlap.add(key)
                excluded = {i for i, query in enumerate(queries) if query.tobytes() in overlap}
            excluded_rows[dataset, split] = excluded
        queries, truth = splits[dataset, split]

        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            assert reader.fieldnames and reader.fieldnames[:8] == [
                "qid", "recall", "dists", "rde", "dr", "latency_ms", "qps", "memusage"], path
            rows = list(reader)
        # The query set's throughput and peak memory: positive, and the same on every row.
        assert rows and len({row["qps"] for row in rows}) == 1 and float(rows[0]["qps"]) > 0, (path, "qps")
        assert len({row["memusage"] for row in rows}) == 1 and float(rows[0]["memusage"]) > 0, (path, "memusage")
        expected_count = metadata["queries"]
        assert expected_count > 0 and len(rows) == expected_count, (path, len(rows), expected_count)
        expected_rows = query_rows(split, len(queries), expected_count, excluded_rows[dataset, split])
        assert [int(row["qid"]) for row in rows] == expected_rows, path
        expected_qids = set(expected_rows)
        ids_path = path.with_name(path.stem + "_ids.csv")
        assert ids_path.exists(), f"Missing returned IDs for {path}"
        returned_ids = {}
        with ids_path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            assert reader.fieldnames == ["qid", "rank", "id"], ids_path
            for row in reader:
                qid = int(row["qid"])
                assert qid in expected_qids, (ids_path, "Unknown qid", qid)
                ids = returned_ids.setdefault(qid, [])
                assert int(row["rank"]) == len(ids), (ids_path, "Invalid rank", row)
                ids.append(int(row["id"]))

        recalls, distance_counts = [], []
        # Each qid is the query's row in the split's file, and the rows are ENDORDataLoader's.
        for row in rows:
            i = int(row["qid"])
            # The first k distinct returned IDs; -1 marks padding.
            returned = list(dict.fromkeys(id for id in returned_ids.get(i, []) if id != -1))[:k]
            assert all(0 <= id < len(base) for id in returned)
            recall = len(set(returned).intersection(truth[i, :k])) / k
            query = np.asarray(queries[i], dtype=np.float64)
            exact = distances(base, query, truth[i, :k], lift)
            found = distances(base, query, returned, lift)
            # A missing result counts as ENDORScorer's farthest possible distance, |q| + M.
            farthest = np.sqrt(query @ query) + np.sqrt(max_norm2)
            found = np.sort(np.concatenate([found, np.full(k - len(returned), farthest)]))
            # A zero distance counts as ENDORScorer's kZeroDistance.
            nonzero = lambda d: np.where(d > 0, d, ZERO_DISTANCE)
            rde = np.mean(nonzero(found) / nonzero(exact) - 1)
            if found.sum():
                dr = exact.sum() / found.sum()
            else:
                dr = 1.0 if exact.sum() == 0 else np.inf
            assert np.isclose(float(row["recall"]), recall, atol=1e-10), (path, i, "recall")
            assert np.isclose(float(row["rde"]), rde, atol=1e-9), (path, i, "rde", row["rde"], rde)
            assert np.isclose(float(row["dr"]), dr, atol=1e-9), (path, i, "dr")
            assert int(row["dists"]) > 0 and float(row["latency_ms"]) > 0
            recalls.append(recall)
            distance_counts.append(int(row["dists"]))

        preparation = list(csv.DictReader(path.with_name(path.stem + "_preparation.csv").open(newline="")))
        assert preparation
        for step in preparation:
            # Only an imported index may have an unknown (empty) build time, and only an index
            # built before build memory was recorded an unknown (empty) peak memory.
            if step["seconds"]:
                assert float(step["seconds"]) >= 0, step
            else:
                assert step["step"] == "index_build", step
            if step["memusage"]:
                assert float(step["memusage"]) > 0, step
            else:
                assert step["step"] == "index_build", step
        summary.append({
            "method": metadata["method"],
            "dataset": dataset,
            "split": split,
            "k": k,
            "target": target,
            "queries": len(rows),
            "mean_recall": float(np.mean(recalls)),
            "mean_dists": float(np.mean(distance_counts)),
            "fraction_meeting_target": float(np.mean(np.array(recalls) >= target)),
            "file": str(path),
        })

    assert summary, "No result files found"
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        with args.summary.open("w") as out:
            writer = csv.DictWriter(out, fieldnames=summary[0].keys())
            writer.writeheader()
            writer.writerows(summary)
    total_rows = sum(run["queries"] for run in summary)
    print(f"Validated {len(summary)} runs / {total_rows} query rows against base vectors and ID ground truth.")


if __name__ == "__main__":
    main()
