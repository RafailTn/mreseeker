#!/usr/bin/env python3
"""Compare a rerun (results/flank_seeds) with the study's numbers (src/flank_seeds/expected). Exit code 1 on a difference.

Rows are matched by their text columns (rows without an expected value are ignored); every number must agree within 1% or 0.001, whichever is larger.

    python3 src/flank_seeds/check_expected.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RES  # noqa: E402

EXP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "expected")
KEYS = {"seed_flank_by_class.tsv": ["set", "cls", "label"], "seed_flank_distance.tsv": ["set", "cls", "side", "dist"],
        "site_type_distance.tsv": ["type", "side", "bin"], "occupancy.tsv": ["stratum"],
        "mixing.tsv": ["stratum", "mirna_species"]}
bad = 0
for f, k in KEYS.items():
    if not os.path.exists(f"{RES}/{f}"):
        print(f"MISSING {f}"); bad += 1
        continue
    e, r = (pd.read_csv(f"{d}/{f}", sep="\t", comment="#").set_index(k).sort_index() for d in (EXP, RES))
    if not e.index.isin(r.index).all() or set(e.columns) - set(r.columns):
        print(f"DIFF {f}: rows or columns differ"); bad += 1
        continue
    a, b = e.to_numpy(float), r.loc[e.index, e.columns].to_numpy(float)
    d = np.abs(a - b) > np.maximum(0.01 * np.abs(a), 0.001) + 1e-12
    d |= np.isnan(a) != np.isnan(b)
    for i, j in np.argwhere(d)[:5]:
        print(f"  {f} {e.index[i]} {e.columns[j]}: expected {a[i, j]}, got {b[i, j]}")
    print(f"{'DIFF' if d.any() else 'OK  '} {f}: {d.sum()} of {a.size} values differ")
    bad += int(d.any())
sys.exit(1 if bad else 0)
