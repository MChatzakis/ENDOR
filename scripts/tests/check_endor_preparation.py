"""Check a fresh sweep: preparation may be shared within it, while its artifacts belong
to the new invocation, and full-scan baselines count the right work.

Usage: python3 scripts/tests/check_endor_preparation.py RESULT_DIR --previous PREVIOUS_RESULT_DIR --methods "METHOD ..."
"""
import argparse
import csv
import json
from pathlib import Path
from validate_endor_results import evaluation_splits

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("--methods", required=True, help="the config's METHODS")
parser.add_argument("--previous", required=True, type=Path, help="first run results")
args = parser.parse_args()

# Every dataset, method, k and target has results for the available testing workloads, and a validation result unless
# skipped. Ada-Ef (and Ada-Ef-faiss) runs on inner-product datasets only, so it has none on L2 datasets. Result
# files are <method>/<dataset>/k<k>/<name>.json.
result_files = list(args.root.glob("*/*/k*/*.json"))
assert result_files, "No result files found"
options = json.loads(result_files[0].read_text())["options"]
metrics = {}  # dataset -> its metric
for result_file in result_files:
    metrics[result_file.parent.parent.name] = json.loads(result_file.read_text())["options"]["metric"]
for dataset, metric in metrics.items():
    methods = [method for method in args.methods.split() if not method.startswith("Ada-Ef") or metric == "inner-product"]
    files = [result_file for result_file in result_files if result_file.parent.parent.name == dataset]
    options = json.loads(files[0].read_text())["options"]
    splits = len(evaluation_splits(options))
    assert {result_file.parent.parent.parent.name for result_file in files} == set(methods), (dataset, metric)
    expected = len(methods) * len(options["k"]) * len(options["target_recalls"]) * splits
    assert len(files) == expected, (dataset, len(files), expected)

# Every model/table/sweep must be produced anew, even with identical options.
previous_artifacts = set()
previous_runs = set()
previous_indexes = {}
for result_file in args.previous.glob("*/*/k*/*.json"):
    metadata = json.loads(result_file.read_text())
    previous_runs.add(metadata["run_directory"])
    if metadata["method"] != "LIRA":  # LIRA learns its own partitions afresh.
        previous_indexes[metadata["method"], metadata["options"]["dataset"]] = metadata["index"]
for preparation in args.previous.glob("*/*/k*/*_preparation.csv"):
    for step in csv.DictReader(preparation.open(newline="")):
        if step["step"] not in ("index_build", "index_load_validate", "partition_conversion"):
            previous_artifacts.add(step["artifact"])
assert previous_artifacts, "No previous preparation artifacts"

# Every reused dependency must have a measured producer in this sweep, with identical cost
# (seconds and peak memory).
producers = set()
for preparation in args.root.glob("*/*/k*/*_preparation.csv"):
    for step in csv.DictReader(preparation.open(newline="")):
        if step["reused"] == "0":
            producers.add((step["step"], step["artifact"], step["seconds"], step["memusage"]))

for result_file in result_files:
    metadata = json.loads(result_file.read_text())
    assert metadata["run_directory"] not in previous_runs, result_file
    if metadata["method"] != "LIRA":
        assert metadata["index"] == previous_indexes[metadata["method"], metadata["options"]["dataset"]], result_file
    preparation = result_file.with_name(result_file.stem + "_preparation.csv")
    for step in csv.DictReader(preparation.open(newline="")):
        if step["step"] == "index_build":
            assert step["reused"] == "1", (preparation, step)
        elif step["reused"] == "1":
            assert (metadata["method"].startswith("ANNiE") or metadata["method"].startswith("DARTH") or
                    (metadata["method"] == "LIRA" and step["step"] == "partition_inputs")), (preparation, step)
            assert "shared-" in step["artifact"], step
            assert (step["step"], step["artifact"], step["seconds"], step["memusage"]) in producers, (preparation, step)
        if step["step"] not in ("index_build", "index_load_validate", "partition_conversion"):
            assert step["artifact"] not in previous_artifacts, (preparation, step)
            assert Path(step["artifact"]).exists(), step
            assert not Path(step["artifact"] + ".seconds").exists(), step
        if step["seconds"]:
            assert float(step["seconds"]) >= 0, (preparation, step)

# Each fixture has 16 lists and 3000 base vectors, so a full scan counts 16 + 3000.
for result_file in args.root.glob("ConANN/*/k*/*.json"):
    if json.loads(result_file.read_text())["target_recall"] != 1:
        continue
    for row in csv.DictReader(result_file.with_suffix(".csv").open(newline="")):
        assert row["full_scan_fallback"] == "1", row
        assert int(row["dists"]) == 3016, row
        assert float(row["recall"]) == 1, row
# REM-IVF reaches target 1 at the smallest nprobe with mean tuning recall 1.
for result_file in args.root.glob("REM-IVF/*/k*/*.json"):
    if json.loads(result_file.read_text())["target_recall"] != 1:
        continue
    for row in csv.DictReader(result_file.with_suffix(".csv").open(newline="")):
        assert row["target_reachable"] == "1" and float(row["tuning_recall"]) == 1, row
        if int(row["nprobe"]) == 16:
            assert int(row["dists"]) == 3016 and float(row["recall"]) == 1, row
print("Fresh preparation, shared-index reuse and exact full-scan work-count checks passed.")
