"""Check that every tuned result chose the best trial of its recorded tuning grid, and that every
tuning target (the options' tuning_target_recalls) was prepared: in tuned_targets.csv for the
methods that choose from one grid per k, in recall_effort.txt for REM, and among every result's
preparation steps for the methods that prepare each target on its own.

Usage: python3 scripts/tests/check_endor_tuning.py RESULT_DIR --methods "METHOD ..."
"""
import argparse
import csv
import json
import math
from pathlib import Path
from validate_endor_results import evaluation_splits

TUNED_METHODS = ["PiP", "PiP-faiss", "LIRA", "LAET-IVF", "LAET-HNSW", "Auncel", "PCE-IVFPQ", "QBAT-IVF", "PatienceEE-IVF", "SPANN-IVF"]
# Methods that prepare each target on its own: a tuning grid (Auncel, QBAT-IVF), a threshold (ConANN)
# or a budget model (ANNiE, untuned: only the stages of its tuning targets are checked).
PER_TARGET_METHODS = ["Auncel", "QBAT-IVF", "ConANN", "ANNiE-simple", "ANNiE-quantile", "ANNiE-simple-faiss", "ANNiE-quantile-faiss"]
# Result columns whose names differ from the grid labels' parameter names.
COLUMN_NAMES = {"ef": "ef_search", "margin": "std_margin"}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("--methods", required=True, help="the config's METHODS")
args = parser.parse_args()


def best_trial(trials, target):
    """The cheapest trial reaching the target, else the highest recall (cheapest on ties)."""
    reaching = [trial for trial in trials if float(trial["recall"]) + 1e-12 >= target]
    if reaching:
        return min(reaching, key=lambda trial: float(trial["mean_dists"])), True
    return min(trials, key=lambda trial: (-float(trial["recall"]), float(trial["mean_dists"]))), False


# Result files are <method>/<dataset>/k<k>/<name>.json.
result_files = list(args.root.glob("*/*/k*/*.json"))
assert result_files, "No result files found"
datasets = {result_file.parent.parent.name for result_file in result_files}
checked = 0
grids = {}  # (dataset, method, run directory, k) -> this invocation's tuning files
per_target_stages = {}  # (dataset, method, run directory, k) -> (options, target stages of its results)
runs = {}
for result_file in result_files:
    metadata = json.loads(result_file.read_text())
    dataset = result_file.parent.parent.name
    method, k, target = metadata["method"], metadata["k"], metadata["target_recall"]
    preparation = list(csv.DictReader(result_file.with_name(result_file.stem + "_preparation.csv").open(newline="")))
    tuning_targets = metadata["options"]["tuning_target_recalls"]
    assert set(metadata["options"]["target_recalls"]) <= set(tuning_targets), result_file
    if method.startswith("REM-"):
        efforts = [Path(step["artifact"]) for step in preparation if step["step"] == "recall_effort.txt"]
        assert len(efforts) == 1, preparation
        assert [float(line.split()[0]) for line in efforts[0].read_text().splitlines()] == tuning_targets, efforts
    if method in PER_TARGET_METHODS:
        # A result lists its own target's stage (k<k>/target<t>) or, for ConANN, threshold
        # (k<k>/target<t>.txt), and those of the tuning-only targets, which no result evaluates.
        stages = {part for step in preparation for part in Path(step["artifact"]).parts if part.startswith("target")}
        suffix = ".txt" if method == "ConANN" else ""
        tuning_only = set(tuning_targets) - set(metadata["options"]["target_recalls"])
        assert stages == {f"target{t:g}{suffix}" for t in tuning_only | {target}}, (result_file, stages)
        per_target_stages.setdefault((dataset, method, metadata["run_directory"], k), (metadata["options"], set()))[1].update(stages)
    if method not in TUNED_METHODS:
        continue
    run = (dataset, method, metadata["run_directory"])
    run_options, settings = runs.setdefault(run, (metadata["options"], set()))
    setting = (k, target, metadata["split"])
    assert setting not in settings, (result_file, "Duplicate evaluation in one invocation")
    settings.add(setting)
    all_tuning_files = [Path(step["artifact"]) for step in preparation if step["step"] == "tuning.csv"]
    # A per-target grid sits in its target's stage; the result's own is that of its target.
    tuning_files = [path for path in all_tuning_files if method not in PER_TARGET_METHODS or f"target{target:g}" in path.parts]
    assert len(tuning_files) == 1, preparation
    trials = list(csv.DictReader(tuning_files[0].open(newline="")))
    assert trials and all(0 <= float(trial["recall"]) <= 1 for trial in trials)
    chosen, reachable = best_trial(trials, target)
    parameters = dict(part.split("=") for part in chosen["parameters"].split(";"))
    for row in csv.DictReader(result_file.with_suffix(".csv").open(newline="")):
        assert row["target_reachable"] == str(int(reachable)), (result_file, row)
        assert math.isclose(float(row["tuning_recall"]), float(chosen["recall"]), rel_tol=1e-9)
        assert math.isclose(float(row["tuning_dists"]), float(chosen["mean_dists"]), rel_tol=1e-9)
        for name, value in parameters.items():
            assert float(row[COLUMN_NAMES.get(name, name)]) == float(value), (result_file, parameters, row)
    grids.setdefault((*run, k), set()).update(all_tuning_files)
    if method not in PER_TARGET_METHODS:
        # The choice of every tuning target, from the same grid.
        selections = [Path(step["artifact"]) for step in preparation if step["step"] == "tuned_targets.csv"]
        assert len(selections) == 1 and selections[0].parent == tuning_files[0].parent, preparation
        rows = list(csv.DictReader(selections[0].open(newline="")))
        assert [float(row["target"]) for row in rows] == tuning_targets, (selections, tuning_targets)
        for row in rows:
            best, reaches = best_trial(trials, float(row["target"]))
            assert row["candidate"] == best["candidate"] and row["parameters"] == best["parameters"] and row["reachable"] == str(int(reaches)), (selections, row)
    checked += 1

# Each invocation must have its own complete sweep, even when RESULTS_DIR holds
# multiple runs with identical settings.
tuned = {method for method in args.methods.split() if method in TUNED_METHODS}
for dataset in datasets:
    assert {method for data, method, _ in runs if data == dataset} == tuned, dataset
for run, (options, settings) in runs.items():
    splits = evaluation_splits(options)
    expected = {(k, target, split) for k in options["k"]
                for target in options["target_recalls"] for split in splits}
    assert settings == expected, (run, settings, expected)
# Auncel and QBAT-IVF tune a grid per tuning target; the others share one grid per k within a run.
for (dataset, method, run_directory, k), files in grids.items():
    options, _ = runs[dataset, method, run_directory]
    assert len(files) == (len(options["tuning_target_recalls"]) if method in ("Auncel", "QBAT-IVF") else 1), (dataset, method, k, files)
# Together, the results of one run at a k list the stage of every tuning target.
for (dataset, method, run_directory, k), (options, stages) in per_target_stages.items():
    suffix = ".txt" if method == "ConANN" else ""
    assert stages == {f"target{t:g}{suffix}" for t in options["tuning_target_recalls"]}, (dataset, method, k, stages)
print(f"Validated {checked} tuned results (validation and testing) against complete tuning grids.")
