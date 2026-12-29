"""Check the run under tight effort ceilings: on every dataset, ten methods, each with a
validation and every available testing result, must report every target as unreachable and stay within their
ceiling.

The ceilings are in the capped config of scripts/tests/run_endor_integration.sh: efSearch 10,
nprobe 1 and a LAET-HNSW guard of 10 layer-zero distances.

Usage: python3 scripts/tests/check_endor_ceilings.py RESULT_DIR
"""
import argparse
import csv
import json
from pathlib import Path
from validate_endor_results import evaluation_splits

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
args = parser.parse_args()

# On every dataset, ten methods, each with a validation and every available testing result. Result files
# are <method>/<dataset>/k<k>/<name>.json.
files = list(args.root.glob("*/*/k*/*.json"))
datasets = {file.parent.parent.name for file in files}
assert datasets, files
for dataset in datasets:
    dataset_files = [file for file in files if file.parent.parent.name == dataset]
    options = json.loads(dataset_files[0].read_text())["options"]
    assert len(dataset_files) == 10 * len(evaluation_splits(options)), dataset_files
for file in files:
    method = json.loads(file.read_text())["method"]
    for row in csv.DictReader(file.with_suffix(".csv").open(newline="")):
        assert row["target_reachable"] == "0", row
        assert float(row["tuning_recall"]) < 1, row
        if "ef_search" in row:
            assert int(row["ef_search"]) == 10, row
        elif method == "REM-IVF":
            assert int(row["nprobe"]) == 1, row
        elif method == "LAET-IVF":
            assert int(row["effort"]) == 1, row
        elif method == "LAET-HNSW":
            # Its budget and guard are checked after every distance.
            assert 0 < int(row["effort"]) <= 10, row
        elif method in ("Auncel", "PCE-IVFPQ", "QBAT-IVF", "SPANN-IVF"):
            assert int(row["lists_scanned"]) == 1, row
        elif method == "PatienceEE-IVF":
            assert int(row["nprobe"]) == 1, row
print(f"Effort ceilings and unreachable targets verified for ten methods on {len(datasets)} datasets.")
