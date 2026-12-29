"""Download the raw files of datasets into dataset_organizer.py's RAW_DIR (and HF_DIR), without
preparing anything. dataset_organizer.py downloads what it is missing itself; this does it ahead,
in a job that needs no whole node (experiments/slurm/download_raw.sbatch), so that the
preparation jobs only compute, and so that datasets sharing a raw file can then be prepared at the
same time: name the largest of a family (DEEP100M, T2I100M), whose rows include the others'.

The files are those dataset_organizer.py reads, downloaded by its own functions:
    DEEP and T2I    the first base rows, LEARN_ROWS learning rows and the testing queries
    GIST1M          the texmex archive, checked and unpacked
    GLOVE1M         Stanford's two GloVe zip files
    UCASELAW7M      both embedding files
    MSMARCO8M       its Hugging Face files (completed if a download stopped)
A stopped download continues where it stopped when this is run again.

    python scripts/download_raw.py DATASET ...
"""
import os
import sys

from huggingface_hub import snapshot_download

import dataset_organizer as organizer


def download_raw(name):
    info = organizer.DATASETS[name]
    if info["kind"] == "files":
        organizer.raw_vectors(name, "base", info["base_vectors"])
        organizer.raw_vectors(name, "learn", organizer.LEARN_ROWS)
        organizer.raw_vectors(name, "query", info["testing_queries"])
    elif info["kind"] == "glove":
        for key in ("base", "words"):
            if not os.path.exists(info[f"{key}_zip"]):
                organizer.download(info[f"{key}_url"], info[f"{key}_zip"])
    elif info["kind"] == "caselaw":
        for key in ("base", "query"):
            if not os.path.exists(info[f"{key}_file"]):
                organizer.download(info[f"{key}_url"], info[f"{key}_file"])
    elif info["kind"] == "msmarco":
        # Always through snapshot_download, which skips complete files and fetches the rest
        # (hf_files only checks that some file of each pattern is there).
        patterns = [info[key] for key in ("corpus", "queries", "query_qrels", "learn_qrels")]
        snapshot_download(repo_id=organizer.COHERE_REPO, repo_type="dataset", allow_patterns=patterns,
                          local_dir=f"{organizer.HF_DIR}/{organizer.COHERE_REPO}", max_workers=8)
    print(f">> Raw files of {name} are in place")


if __name__ == "__main__":
    names = sys.argv[1:]
    if not names or any(name not in organizer.DATASETS for name in names):
        sys.exit(f"Name the datasets, from: {', '.join(organizer.DATASETS)}")
    for name in names:
        download_raw(name)
