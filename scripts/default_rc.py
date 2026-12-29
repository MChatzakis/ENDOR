"""Write generated/query.default.rc.txt for datasets whose workloads are already generated: the
relative contrast of every default testing query (query_generator.write_default_rc), so analyses
can place the default workload on an RC axis next to the generated ones.

    python scripts/default_rc.py GLOVE1M DEEP10M
"""
import sys

import dataset_organizer as organizer
import query_generator

if __name__ == "__main__":
    names = sys.argv[1:]
    if not names or any(name not in organizer.DATASETS for name in names):
        sys.exit(f"Name the datasets, from: {', '.join(organizer.DATASETS)}")
    for name in names:
        (metric,) = organizer.DATASETS[name]["metrics"]
        query_generator.write_default_rc(name, organizer.vectors_path(name, "base"), metric,
                                         organizer.vectors_path(name, "query"))
