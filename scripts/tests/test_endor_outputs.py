"""Validate the C++ evaluator's output and regression-test incomplete/empty results.

Usage: python3 scripts/tests/test_endor_outputs.py DATA_DIR TEST_OUTPUT_DIR
Run test_endor_outputs.cpp first with the same arguments.
"""
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

data, root = map(Path, sys.argv[1:])
metadata_files = list((root / "results").glob("*/*/k*/*.json"))
assert len(metadata_files) == 1, "Experiments created separate result files"
metadata_path = metadata_files[0]
metadata = json.loads(metadata_path.read_text())
expected_string = 'quotes" backslash\\ newline\n carriage\r tab\t' + ''.join(map(chr, range(32)))
assert metadata["options"]["settings"]["escape_test"] == expected_string
assert metadata["options"]["num_experiments"] == 2
result_path = metadata_path.with_suffix(".csv")
ids_path = metadata_path.with_name(metadata_path.stem + "_ids.csv")
prep_path = metadata_path.with_name(metadata_path.stem + "_preparation.csv")
with prep_path.open(newline="") as stream:
    preparation = list(csv.DictReader(stream))
assert preparation[0]["artifact"] == 'a"b\\c\nd\re\tf', preparation
with result_path.open(newline="") as stream:
    reader = csv.DictReader(stream)
    fields, rows = reader.fieldnames, list(reader)
assert len(rows) == 2 and all(row["dists"] == "10" for row in rows), rows
expected = list(csv.DictReader((root / "expected.csv").open()))
for row, timing in zip(rows, expected):
    assert abs(float(row["latency_ms"]) - float(timing["latency_ms"])) < 3, (row, timing)
# One thread searched every query of every pass, so the passes' wall-clock time is at least the
# sum of their latencies: the query set's throughput, the same on every row, is at most the
# queries over that sum.
qps_values = {float(row["qps"]) for row in rows}
qps = qps_values.pop()
assert not qps_values and 0 < qps <= 1000 * len(rows) / sum(float(row["latency_ms"]) for row in rows) * 1.001, rows

def validate(success):
    result = subprocess.run([sys.executable, str(Path(__file__).with_name("validate_endor_results.py")),
                             str(data), str(root / "results")], capture_output=True, text=True)
    assert (result.returncode == 0) == success, result.stdout + result.stderr

def write_rows(values):
    with result_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(values)

validate(True)
original_ids = ids_path.read_text()
try:
    write_rows([])
    validate(False)
    write_rows(rows[:1])
    validate(False)
    write_rows([rows[0], rows[0]])
    validate(False)
    # The second query returned no IDs (test_endor_outputs.cpp), a legitimate empty answer: recall 0,
    # and a finite RDE and DR, each missing result counting as |q| + M away. The first validate(True)
    # rescored it; scoring it as infinite RDE and zero DR must fail.
    assert float(rows[1]["recall"]) == 0 and math.isfinite(float(rows[1]["rde"])) and float(rows[1]["dr"]) > 0, rows[1]
    write_rows([rows[0], dict(rows[1], rde="inf", dr="0")])
    validate(False)
    ids_path.write_text("")
    validate(False)
    ids_path.write_text("qid,rank,id\n")
    # Missing IDs for a claimed perfect answer must still fail validation.
    write_rows(rows)
    validate(False)
finally:
    write_rows(rows)
    ids_path.write_text(original_ids)
print("Latency averaging, single-file output, escaping and validator regressions passed.")
