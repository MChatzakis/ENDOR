#!/usr/bin/env python3
"""Write two small deterministic datasets in ENDORDataLoader's layout (src/endor/endor_dataloader.hpp):
GLOVE1M, unnormalised vectors searched by inner product (MIPS), and DEEP10M, searched by L2.
Each has 3000 base vectors of dimension 16, and 128 queries in every split, including
generated easy/medium/hard/veryhard/veryveryhard/veryveryveryhard testing sets. DEEP10M includes deliberate cross-split duplicates."""
import argparse
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('directory', type=Path)
args = parser.parse_args()


def write(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as out:
        for row in values:
            np.array([values.shape[1]], dtype='int32').tofile(out)
            row.tofile(out)


def make(name, base_size, sizes, seed, inner_product):
    """One dataset: the base vectors, then each split's queries and their exact ground truth,
    nearest first (the largest inner products, or the smallest squared L2 distances)."""
    root = args.directory / name
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    base = (rng.normal(size=(3000, 16)) * rng.uniform(.1, 3, (3000, 1))).astype('float32')
    write(root / f'base.{base_size}.fvecs', base)
    prefix = 'innprod.' if inner_product else 'l2.'
    prepared = {}
    # The harder workloads last, so the earlier splits draw the same queries as before they were added.
    for split in ['learn', 'validation', 'tuning', 'query', 'easy', 'medium', 'hard', 'veryhard', 'veryveryhard', 'veryveryveryhard']:
        queries = rng.normal(size=(128, 16)).astype('float32')
        # Exercise overlap filtering and original-row ground-truth alignment on
        # every L2 runner, including generated testing workloads.
        if name == 'DEEP10M' and split in ('validation', 'query', 'hard'):
            queries[0] = prepared['learn'][0]
        prepared[split] = queries
        if inner_product:
            values = queries @ base.T
            ids = np.argsort(-values, axis=1).astype('int32')
        else:
            # Squared L2 distances, in float64 so that close distances sort exactly.
            q, b = queries.astype('float64'), base.astype('float64')
            values = (q ** 2).sum(1)[:, None] - 2 * q @ b.T + (b ** 2).sum(1)[None, :]
            ids = np.argsort(values, axis=1).astype('int32')
        if split in sizes:
            query_path = root / f'{split}.{sizes[split]}.fvecs'
            truth_stem = root / f'{prefix}{split}.groundtruth.{sizes[split]}.k5000'
        else:
            query_path = root / 'generated' / f'query.{split}.fvecs'
            truth_stem = root / 'generated' / f'{prefix}query.{split}.groundtruth.k5000'
        write(query_path, queries)
        write(Path(str(truth_stem) + '.ivecs'), ids)
        write(Path(str(truth_stem) + '.fvecs'),
              np.take_along_axis(values, ids, axis=1).astype('float32'))


# The sizes in each dataset's file names (src/endor/endor_dataloader.hpp); every file holds 128 queries.
SIZES = {'learn': '80K', 'validation': '1K', 'tuning': '1K', 'query': '10K'}
make('GLOVE1M', '1183514', SIZES, 901, inner_product=True)
make('DEEP10M', '10M', SIZES, 902, inner_product=False)
