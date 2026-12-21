#!/usr/bin/env python3
"""Regression check: does a fresh run still produce the recorded numbers?

    python3 src/viral/check_expected.py [--update]

Three things are checked, because the first two alone let a wrong number reach a reader:

1. **Dataset shapes** -- ``expected/dataset_shapes.tsv`` against the sets on disk.
2. **Reported CSVs, value by value** -- every file in ``REPORTED`` against its snapshot
   in ``expected/``. Until 2026-12-16 only ``viral_evaluation.csv`` was compared this
   way and the rest were checked for *presence* alone, so a changed FROC or gene-level
   number moved silently.
3. **Prose tables against those CSVs** -- the headline tables in
   ``results/viral/README.md`` are parsed out of the markdown and compared with the CSV
   they are supposed to report (``TABLES`` below). No manuscript is covered: the Greek
   draft was deleted, and the English one is a .docx this parser cannot read.

Check 3 exists because 1 and 2 compare the pipeline with *itself*: they pin a rebuild
against a frozen snapshot, and say nothing about whether the tables a reader sees were
transcribed correctly. They were not. The seed-shared Seed6mer cell of R1a read 0.591
against 0.617 in the CSV -- contradicting the controls table four sections below it in
the same file -- and passed this script for as long as it existed. A document number is
a published number; it is checked here or it is checked by nobody.

``--update`` rewrites the expected files from the current results -- do that only when a
change to the pipeline is meant to move the numbers, and say why in the commit. It never
rewrites a document: check 3 has no snapshot to refresh, by design, since a transcription
error would simply be adopted.

The TarBase crawl is the one part that is not frozen: the database can gain curation, so
a changed row count here is informative rather than automatically a bug. The tolerance is
tight on metrics (1e-6) and the shapes are reported as a diff, not an assertion failure
on exact equality.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
EXP = HERE / "expected"
RESULT = ROOT / "results" / "viral_evaluation.csv"
# Every CSV the arms are reported from. All of them are now compared value by value
# against expected/<name>.tsv; a missing file is still its own failure, because a scoring
# step that never ran used to leave this script printing OK with its output missing from
# disk -- which is how a deposit that lacks an intermediate, or a skipped build step,
# slips through.
REPORTED = ["viral_evaluation.csv", "viral_genelevel.csv", "viral_microt_recall.csv",
            "viral_microt_fpr_sweep.csv", "viral_froc_utr3.csv",
            "viral_froc_ladder_utr3.csv", "viral_froc_curve_utr3.csv",
            "viral_froc_subsets_utr3.csv",
            # All three arms, unlike the families above, which are pinned on KSHV only.
            # This is the table Figure 4 is drawn from, and the one that silently went
            # short of two predictors because nothing here was watching it.
            "viral_froc_yield_utr3.csv",
            "viral_froc_yield_ebv_snu719_min2_utr3.csv",
            "viral_froc_yield_ebv_akata_min2_utr3.csv"]
KEY = ["dataset", "stratum", "predictor"]
METRICS = ["n_samples", "n_positive", "n_negative", "average_precision", "roc_auc",
           "twin_auc", "twin_p", "recall_at_0p5", "recall_at_0p7", "recall_at_youden",
           "recall_at_fpr10"]
# Imported rather than restated: a set added to the evaluation but forgotten here would
# silently drop out of the regression check, which is the one place a shape change is
# meant to be caught.
sys.path.insert(0, str(HERE))
from eval_viral import SETS  # noqa: E402

# --- check 3: the tables a reader actually sees -------------------------------
# Markdown column label -> CSV stratum. The Greek draft (results/viral/paper_el.md) was
# dropped along with its three table checks; its labels are kept here because they cost
# nothing and the .docx built from it is still on disk.
STRATA = {
    "all": "all", "3'UTR": "region_3UTR", "CDS": "region_CDS",
    "seed-free": "seed_free", "seed-novel": "seed_novel", "seed-shared": "seed_shared",
    "όλα": "all", "3′UTR": "region_3UTR", "χωρίς σπόρο": "seed_free",
    "σπόρος νέος": "seed_novel", "σπόρος κοινός": "seed_shared",
    "EBV": "EBV", "KSHV": "KSHV",
}
# Markdown predictor header -> CSV predictor.
PREDICTORS = {"MRESeeker": "MRESeeker", "TargetScanCnn": "TargetScanCnn_McGeary2019",
              "Seed6mer": "Seed6mer", "Random": "Random"}
# (document, the line the table follows, CSV, metric column, dataset, what the count
# column holds). ``n_unit`` is declared per table because documents can disagree: R1a's
# "n pairs" column holds set *rows* (2x the pairs). Declaring it is what keeps such a
# difference checked rather than merely known.
#
# Only results/viral/README.md is covered. The Greek draft's three tables were removed
# with the draft itself; the English manuscript is a .docx, which this markdown parser
# cannot read, so **no manuscript table is checked here**. Do not read an OK from this
# script as "every published number is pinned" until that gap is closed.
TABLES = [
    dict(doc="results/viral/README.md", after="#### R1a", csv="viral_evaluation.csv",
         metric="twin_auc", dataset="kshv_hyb_min2_twin", n_unit="rows"),
]


def _read(path, sep: str = ","):
    """Read a results table without losing the last bits of its floats.

    pandas's default C parser is not round-trip exact: it can land a ULP or two off the
    decimal in the file, differently for a .csv and for the .tsv written back from it.
    That is what made these snapshots near-copies rather than copies -- the drift was
    ~3e-11, far under the 1e-6 tolerance, so it never failed anything, but a reference
    file that does not equal what it is a reference for is a trap for the next reader.
    """
    return pd.read_csv(path, sep=sep, float_precision="round_trip")


def _cell(text: str) -> float | None:
    """First number in a markdown cell, or None if it holds no number.

    Handles bold markers, bracketed confidence intervals, decimal commas and the
    thin/narrow spaces both documents use as thousands separators.
    """
    t = re.sub(r"\[[^\]]*\]", "", text)                 # drop the CI
    t = t.replace("*", "").replace(" ", "").replace(" ", "")
    t = re.sub(r"(?<=\d)[  ](?=\d)", "", t)             # 10 877 -> 10877
    t = t.strip()
    if not t or t == "---":
        return None
    m = re.search(r"-?\d+(?:[.,]\d+)?", t)
    return float(m.group(0).replace(",", ".")) if m else None


def _rows(doc: Path, after: str) -> list[list[str]]:
    """The first markdown table following a line that starts with ``after``."""
    lines = doc.read_text().splitlines()
    start = next((i for i, l in enumerate(lines) if l.startswith(after)), None)
    if start is None:
        return []
    i = start
    while i < len(lines) and not lines[i].lstrip().startswith("|"):
        i += 1
    out = []
    while i < len(lines) and lines[i].lstrip().startswith("|"):
        out.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
        i += 1
    return out


def check_tables(tol: float = 5e-4) -> int:
    """Compare the published tables with the CSVs they report. Returns a failure count.

    The tolerance is half a unit in the last place the documents print (3 decimals), so
    a cell is wrong only if it does not round to the CSV value.
    """
    fails = 0
    for spec in TABLES:
        doc = ROOT / spec["doc"]
        src = ROOT / "results" / spec["csv"]
        if not doc.exists():
            # Not a failure: a document may be deliberately outside the repository
            # (.gitignore), so a clone has only the tracked ones to check. A document
            # that *is* present is always checked.
            print(f"table  {spec['doc']:30} {spec['after']:9} absent -- skipped")
            continue
        if not src.exists():
            print(f"TABLE  {spec['doc']} after {spec['after']}: {spec['csv']} missing")
            fails += 1
            continue
        rows = _rows(doc, spec["after"])
        if len(rows) < 3:
            print(f"TABLE  {spec['doc']} after {spec['after']}: no table found")
            fails += 1
            continue
        header, body = rows[0], rows[2:]
        cols = {j: PREDICTORS[h.replace("*", "").strip()]
                for j, h in enumerate(header)
                if h.replace("*", "").strip() in PREDICTORS}
        if not cols:
            print(f"TABLE  {spec['doc']} after {spec['after']}: no predictor columns "
                  f"in {header}")
            fails += 1
            continue
        d = pd.read_csv(src)
        d = d[d.dataset == spec["dataset"]]
        # The twin CSVs count pairs as n_positive; the gene-level CSV has n_pairs.
        n_col = next((c for c in ("n_pairs", "n_positive") if c in d), None)
        checked = 0
        for r in body:
            label = r[0].replace("*", "").strip()
            stratum = STRATA.get(label)
            if stratum is None or len(r) <= max(cols):
                continue
            sub = d[d.stratum == stratum]
            if sub.empty:
                print(f"TABLE  {spec['doc']} {spec['after']} {label}: "
                      f"no {spec['dataset']}/{stratum} row in {spec['csv']}")
                fails += 1
                continue
            # the count column, in whichever unit this document prints
            got_n = _cell(r[1]) if len(r) > 1 else None
            if got_n is not None and n_col:
                want = float(sub[n_col].iloc[0]) * (2 if spec["n_unit"] == "rows" else 1)
                if abs(got_n - want) > 0.5:
                    print(f"TABLE  {spec['doc']} {spec['after']} {label} n: "
                          f"document {got_n:.0f} vs {spec['csv']} {want:.0f} "
                          f"({spec['n_unit']})")
                    fails += 1
                checked += 1
            for j, pred in cols.items():
                got = _cell(r[j])
                row = sub[sub.predictor == pred]
                if got is None or row.empty:
                    continue
                want = float(row[spec["metric"]].iloc[0])
                checked += 1
                if abs(got - want) > tol:
                    print(f"TABLE  {spec['doc']} {spec['after']} {label}/{pred}: "
                          f"document {got} vs {spec['csv']} {want:.6f}")
                    fails += 1
        print(f"table  {spec['doc']:30} {spec['after']:9} {checked:3d} cells checked")
    return fails


def check_reported(tol: float) -> int:
    """Value-by-value comparison of every reported CSV with its snapshot."""
    fails = 0
    for name in REPORTED:
        f = ROOT / "results" / name
        if not f.exists() or f.stat().st_size == 0:
            print(f"ABSENT {name}: not produced -- see the build order in "
                  f"src/viral/README.md")
            fails += 1
            continue
        if name == "viral_evaluation.csv":
            continue                      # compared on its own keys below
        ep = EXP / name.replace(".csv", ".tsv")
        if not ep.exists():
            print(f"no expected/{ep.name} yet (run with --update)")
            continue
        got, exp = _read(f), _read(ep, sep="\t")
        if list(got.columns) != list(exp.columns):
            print(f"COLS   {name}: expected {list(exp.columns)} got {list(got.columns)}")
            fails += 1
            continue
        if len(got) != len(exp):
            print(f"ROWS   {name}: expected {len(exp)} rows got {len(got)}")
            fails += 1
            continue
        keys = [c for c in exp.columns if exp[c].dtype == object]
        if keys:                          # order-independent comparison
            got = got.sort_values(keys).reset_index(drop=True)
            exp = exp.sort_values(keys).reset_index(drop=True)
        bad = 0
        for c in exp.columns:
            if c in keys:
                ne = got[c].astype(str) != exp[c].astype(str)
                for i in ne[ne].index[:3]:
                    print(f"CELL   {name} row {i} {c}: expected {exp.loc[i, c]} "
                          f"got {got.loc[i, c]}")
                bad += int(ne.sum())
            else:
                d = (pd.to_numeric(exp[c], errors="coerce")
                     - pd.to_numeric(got[c], errors="coerce")).abs()
                for i in d[d > tol].index[:3]:
                    print(f"CELL   {name} row {i} {c}: expected {exp.loc[i, c]} "
                          f"got {got.loc[i, c]}")
                bad += int((d > tol).sum())
        if bad:
            print(f"       {name}: {bad} cell(s) differ")
            fails += bad
    return fails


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
    ap.add_argument("--tables-only", action="store_true",
                    help="only check the published tables against the CSVs")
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
        n = 2
        for name in REPORTED:
            if name == "viral_evaluation.csv":
                continue
            f = ROOT / "results" / name
            if f.exists() and f.stat().st_size:
                _read(f).to_csv(EXP / name.replace(".csv", ".tsv"),
                                sep="\t", index=False)
                n += 1
        print(f"updated {n} files in {EXP}")
        print("note: the published tables are NOT snapshotted -- "
              "check_expected.py --tables-only compares them with the CSVs directly")
        return 0

    if args.tables_only:
        fails = check_tables()
        print("FAIL" if fails else "OK: published tables match the CSVs")
        return 1 if fails else 0

    fails = 0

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

    fails += check_reported(args.tol)
    fails += check_tables()

    print("FAIL" if fails else "OK: results match expected/, and the published "
                              "tables match the results")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
