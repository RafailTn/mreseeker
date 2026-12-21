#!/usr/bin/env python3
"""Total predicted sites per miRNA at every operating point of the free-response scan.

    pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 \
        src/viral/froc_yield.py --dataset kshv_hyb_min2 [--arm utr3] [--predictor ...]

Writes results/viral_froc_yield_<tag>.csv: one row per (predictor, threshold) of the
published curve in results/viral_froc_curve_<tag>.csv, with the number of *calls* that
threshold makes.

**`froc_scan.py score` now writes this table itself**, from the same run that writes the
curve, because `evaluate` already counts the runs and was throwing the count away. This
script is no longer part of the pipeline: it stays as an independent recount, useful to
re-derive the table from a published curve without re-running `score`, and as a check on
`score` (it reproduces `false_calls` and `found` before writing). Prefer `score`. Running
this rewrites the file from scratch, so `--predictor` leaves out every predictor it does
not name -- which is how Custom and context++ went missing from it in the first place.

Why this exists. The curve CSV stores `false_calls` -- merged runs of passing windows
that touch no observed site -- because a free-response benchmark is scored against a
false-call budget. A yield plot needs the other count: every call, hit or miss, which is
the x axis of "predicted sites per miRNA". That cannot be recovered from the stored
columns. `false_calls + found` looks like it should be it and is not: several observed
sites can sit inside one predicted run, so it over-counts by the number of such
collisions -- 29% for MRESeeker at the 0.1x budget, where exactly 96 runs hold 195 sites.
The error is worst at the strict end, which is the end a yield plot is read at. So the
runs are recounted here, from the same scores and the same thresholds, by the same
run-merging rule `froc_scan.evaluate` uses, and the recount reproduces `false_calls` and
`found` as a check on the alignment before `calls` is written.

Cost: one pass over the arm's score vector per threshold (~320 thresholds per predictor).
Minutes for KSHV (6M windows), ~1 h for EBV SNU719 (54M).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "viral"))
import froc_scan as F  # noqa: E402

RESULTS = REPO / "results"


def counts(s: np.ndarray, thr: float, blk_start: np.ndarray, is_pos: np.ndarray,
           pos_rows: list[np.ndarray]) -> tuple[int, int, int]:
    """(all calls, false calls, observed sites found) at *thr*.

    The run rule is `froc_scan.evaluate`'s, verbatim: a run starts at a passing row that
    is either preceded by a non-passing row or is the first row of its block, and a run is
    a false call when no positive row inside it passes.
    """
    p = s >= thr
    if not p.any():
        return 0, 0, 0
    prev = np.empty_like(p)
    prev[0] = False
    prev[1:] = p[:-1]
    starts = np.where(p & (~prev | blk_start))[0]
    hit_run = np.maximum.reduceat((is_pos & p).astype(np.int8), starts) > 0
    found = sum(bool(p[r].any()) for r in pos_rows)
    return len(starts), int((~hit_run).sum()), found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=F.DEFAULT_DATASET)
    ap.add_argument("--arm", default="utr3")
    ap.add_argument("--predictor", nargs="*", default=None,
                    help="default: every predictor in the curve CSV")
    a = ap.parse_args()

    F.DATASET = a.dataset
    tag = F.tag(a.arm)
    curve = RESULTS / f"viral_froc_curve_{tag}.csv"
    if not curve.exists():
        sys.exit(f"no curve for {tag}: {curve} -- run `froc_scan.py curve` first")
    cv = pd.read_csv(curve, float_precision="round_trip")

    ix = F.index_arm(a.arm)
    n_mir = len(ix["mirnas"])
    blk_start = np.zeros(ix["n_rows"], dtype=bool)
    blk_start[ix["off"][:-1]] = True
    is_pos = np.zeros(ix["n_rows"], dtype=bool)
    for r in ix["pos_rows"]:
        is_pos[r] = True
    P = len(ix["pos_rows"])
    print(f"{tag}: {ix['n_rows']:,} windows  {n_mir} miRNAs  {P:,} observed sites")

    names = a.predictor or sorted(cv.predictor.unique())
    rows = []
    for n in names:
        sf = F.OUTD / tag / f"scores_{n}.npy"
        if not sf.exists():
            print(f"  {n}: no scores at {sf} -- skipped")
            continue
        s = np.load(sf)
        g = cv[cv.predictor == n]
        t0 = time.time()
        for i, r in enumerate(g.itertuples(), 1):
            calls, fc, found = counts(s, r.threshold, blk_start, is_pos, ix["pos_rows"])
            # The recount must land on the published row it came from; if it does not, the
            # score file and the curve are out of step and the x axis would be fiction.
            if fc != r.false_calls or found != r.found:
                sys.exit(f"{n} @ {r.threshold!r}: recount ({fc} false, {found} found) "
                         f"!= curve ({r.false_calls}, {r.found})")
            rows.append(dict(arm=a.arm, predictor=n, threshold=r.threshold, calls=calls,
                             calls_per_mirna=calls / n_mir, false_calls=fc, found=found,
                             positives=P, recall=found / P,
                             # Not a precision: several observed sites can sit inside one
                             # call, so this exceeds 1 at strict thresholds (MRESeeker
                             # calls 20 sites and lands on 31 at 1 call per miRNA). The
                             # published precision in viral_froc_<tag>.csv is the
                             # benchmark's, found/(found+false_calls), and stays there.
                             sites_per_call=found / calls if calls else np.nan))
            if i % 50 == 0:
                print(f"  {n}: {i}/{len(g)} points, {time.time() - t0:.0f}s", flush=True)
        print(f"  {n}: {len(g)} points in {time.time() - t0:.0f}s")

    out = RESULTS / f"viral_froc_yield_{tag}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
