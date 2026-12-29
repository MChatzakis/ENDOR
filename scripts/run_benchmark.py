#!/usr/bin/env python3
"""Run the benchmark notebook's code cells on one fresh reproduction run.

Usage: python scripts/run_benchmark.py RUN_DIRECTORY
The directory must contain experiments/endor.conf and the completed results.
"""

import json
import os
from pathlib import Path
import shutil
import sys

from IPython.display import display


if len(sys.argv) != 2:
    sys.exit(__doc__)

run_dir = Path(sys.argv[1]).resolve()
if not (run_dir / "experiments" / "endor.conf").is_file():
    sys.exit(f"Missing run configuration: {run_dir / 'experiments' / 'endor.conf'}")
# The notebook in the repository: this script is in scripts/, the notebook in analysis/.
notebook_path = Path(__file__).resolve().parents[1] / "analysis" / "benchmark.ipynb"
notebook = json.loads(notebook_path.read_text())
analysis_dir = run_dir / "analysis"
for directory in (analysis_dir / "figures" / "plots", analysis_dir / "figures" / "plots_supplementary", analysis_dir / "benchlogs", run_dir / "docs"):
    directory.mkdir(parents=True, exist_ok=True)

# These corrections apply to older results only, so a fresh run turns them off.
# ADAEF_BATCHED_MOMENTS and ANNIE_ALL_TARGETS: fresh runs already include the code changes.
# SCALE_ESTIMATES_ON estimates the QPS and setup times of DEEP50M, DEEP100M, T2I50M and T2I100M
# from the 10M runs. It belongs on only when the dataset sizes ran in separate jobs at different
# speeds (on different nodes, NUMA placements or machines), as the cluster runs behind the paper
# did. A fresh run of every size under the same conditions reports what it measured; if a fresh
# run also spreads the sizes over such jobs, remove SCALE_ESTIMATES_ON from this list. The
# notebook's job-speed check (cell scale-estimates, printed either way) tells: every job's speed
# within SCALE_SPEED_BAND means the sizes ran at the same speed.
# Keep the notebook's Quake reporting convention: it omits partition conversion cost.
for name in ("ADAEF_BATCHED_MOMENTS", "ANNIE_ALL_TARGETS", "SCALE_ESTIMATES_ON"):
    old = f"{name} = True"
    new = f"{name} = False"
    matches = 0
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            matches += source.count(old)
            cell["source"] = source.replace(old, new).splitlines(keepends=True)
    if matches != 1:
        sys.exit(f"Expected exactly one {old!r} in the notebook, found {matches}")

# Save precisely the notebook used here, without the original run's stored output.
for cell in notebook["cells"]:
    if cell["cell_type"] == "code":
        cell["outputs"] = []
        cell["execution_count"] = None
(analysis_dir / "benchmark.ipynb").write_text(json.dumps(notebook, indent=1) + "\n")
os.environ.setdefault("MPLBACKEND", "Agg")
os.chdir(analysis_dir)
namespace = {"__name__": "__main__", "display": display}
latex = shutil.which("pdflatex") or shutil.which(str(Path("~/.TinyTeX/bin/x86_64-linux/pdflatex").expanduser())) or shutil.which("/path/to/texlive/bin/pdflatex")
for number, cell in enumerate(notebook["cells"]):
    if cell["cell_type"] != "code":
        continue
    source = "".join(cell["source"])
    if "PDFLATEX_CANDIDATES" in source and latex is None:
        source, marker, _ = source.partition("\npdflatex = None\n")
        if not marker:
            sys.exit("Could not locate the notebook's supplementary PDF compilation step")
        print(f"Cell {number}: pdflatex is unavailable; generating the tables without compiling the supplementary PDF.", flush=True)
    print(f"Executing notebook cell {number}", flush=True)
    exec(compile(source, f"{notebook_path}:cell-{number}", "exec"), namespace)
