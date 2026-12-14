#!/usr/bin/env python3
"""Regression check: does a fresh run still produce the recorded numbers?

    python3 src/viral/check_expected.py [--update]

Compares results/viral_evaluation.csv against src/viral/expected/viral_evaluation.tsv
on the metric columns, and the dataset shapes against expected/dataset_shapes.tsv.
``--update`` rewrites the expected files from the current results -- do that only when a
change to the pipeline is meant to move the numbers, and say why in the commit.

The TarBase crawl is the one part that is not frozen: the database can gain curation, so
a changed row count here is informative rather than automatically a bug. The tolerance is
tight on metrics (1e-6) and the shapes are reported as a diff, not an assertion failure
on exact equality.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
EXP = HERE / "expected"
RESULT = ROOT / "results" / "viral_evaluation.csv"
# Every CSV the arms are reported from. Only viral_evaluation.csv is compared value by
# value below; the rest are checked for presence, because a scoring step that never ran
# used to leave this script printing OK with its output missing from disk -- which is how
# a deposit that lacks an intermediate, or a skipped build step, slips through.
REPORTED = ["viral_evaluation.csv", "viral_genelevel.csv", "viral_microt_recall.csv",
            "viral_microt_fpr_sweep.csv", "viral_froc_utr3.csv",
            "viral_froc_ladder_utr3.csv", "viral_froc_curve_utr3.csv",
            "viral_froc_subsets_utr3.csv"]
KEY = ["dataset", "stratum", "predictor"]
METRICS = ["n_samples", "n_positive", "n_negative", "average_precision", "roc_auc",
           "twin_auc", "twin_p", "recall_at_0p5", "recall_at_0p7", "recall_at_youden",
           "recall_at_fpr10"]
# Imported rather than restated: a set added to the evaluation but forgotten here would
# silently drop out of the regression check, which is the one place a shape change is
# meant to be caught.
sys.path.insert(0, str(HERE))
from eval_viral import SETS  # noqa: E402


def shapes() -> pd.DataFrame:
    rows = []
    for s in SETS:
        p = ROOT / "data" / "viral" / f"{s}.tsv"
        if not p.exists():
            continue
        d = pd.read_csv(p, sep="\t")
        rows.append(dict(dataset=s, n=len(d), n_positive=int((d.label == 1).sum()),
                         n_mirnas=d.noncodingRNA.nunique(),
                         n_windows=d.gene.nunique()))
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--update", action="store_true")
    ap.add_argument("--tol", type=float, default=1e-6)
    args = ap.parse_args()

    if not RESULT.exists():
        sys.exit(f"{RESULT} not found; run src/viral/eval_viral.py score first")
    got = pd.read_csv(RESULT)
    sh = shapes()

    EXP.mkdir(exist_ok=True)
    if args.update:
        got[KEY + [c for c in METRICS if c in got]].to_csv(
            EXP / "viral_evaluation.tsv", sep="\t", index=False)
        sh.to_csv(EXP / "dataset_shapes.tsv", sep="\t", index=False)
        print(f"updated {EXP}/viral_evaluation.tsv and dataset_shapes.tsv")
        return 0

    fails = 0
    for name in REPORTED:
        f = ROOT / "results" / name
        if not f.exists() or f.stat().st_size == 0:
            print(f"ABSENT {name}: not produced -- see the build order in src/viral/README.md")
            fails += 1

    ep = EXP / "dataset_shapes.tsv"
    if ep.exists():
        exp = pd.read_csv(ep, sep="\t")
        m = exp.merge(sh, on="dataset", how="outer", suffixes=("_exp", "_got"))
        for _, r in m.iterrows():
            for c in ("n", "n_positive", "n_mirnas", "n_windows"):
                a, b = r.get(f"{c}_exp"), r.get(f"{c}_got")
                if pd.isna(a) or pd.isna(b) or a != b:
                    print(f"SHAPE  {r.dataset:11} {c:11} expected {a} got {b}")
                    fails += 1
    else:
        print("no expected/dataset_shapes.tsv yet (run with --update)")

    ep = EXP / "viral_evaluation.tsv"
    if ep.exists():
        exp = pd.read_csv(ep, sep="\t")
        m = exp.merge(got, on=KEY, how="outer", suffixes=("_exp", "_got"), indicator=True)
        for _, r in m[m._merge != "both"].iterrows():
            print(f"ROW    {'/'.join(str(r[k]) for k in KEY)}: only in "
                  f"{'expected' if r._merge == 'left_only' else 'results'}")
            fails += 1
        for c in METRICS:
            if f"{c}_exp" not in m:
                continue
            d = (m[f"{c}_exp"] - m[f"{c}_got"]).abs()
            for i in d[d > args.tol].index:
                print(f"METRIC {'/'.join(str(m.loc[i, k]) for k in KEY)} {c}: "
                      f"expected {m.loc[i, f'{c}_exp']:.6f} got {m.loc[i, f'{c}_got']:.6f}")
                fails += 1
    else:
        print("no expected/viral_evaluation.tsv yet (run with --update)")

    print("FAIL" if fails else "OK: results match expected/")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
