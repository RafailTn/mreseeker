#!/usr/bin/env python3
"""Yield curves: experimentally observed sites recovered against predictions made.

    pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 \
        src/viral/panel_froc_yield.py [--xmax 1000] [--name panel_froc_yield]

Reads results/viral_froc_yield_<tag>.csv (src/viral/froc_yield.py) and the published
operating points in results/viral_froc_<tag>.csv; writes
results/figures/panel_froc_yield.{png,svg,pdf}.

The axes are the ones Alexiou et al. (Bioinformatics 2009, 25:3049) put a generation of
target predictors on: how many sites a program calls per miRNA against how many of the
experimentally observed sites it thereby recovers. That plot asked its question of whole
3'UTRs with no threshold anyone could compare, which is the same situation the viral
predictors are in -- so it is the right frame for this arm, and unlike a twin AUC it
cannot be rescued by a convenient operating point: a program that recovers sites only by
calling everything shows up as a curve that hugs the bottom until x is enormous.

Read it as a cost axis, not an accuracy axis. x is every call the threshold makes, hit or
miss, so a point at x = 100 says "to find this many real sites you must also hand a
biologist 100 predictions per miRNA to test". The dotted ceiling is every observed site
in the arm; Random is the honest floor, since the scan space is ~0.04% positive and a
uniform scorer recovers sites only in proportion to the ground it covers.

Two things the curve does not say. Observed sites are the chimeric reads' calls, so
"missed" means unobserved in those libraries, not absent; and a predicted site is a
merged run of passing windows, so x counts loci, not windows. The curve is drawn only up
to the fold -- past ~19,000 calls per miRNA the runs start merging into each other and
the count falls again, which is an artefact of counting loci, not a return of specificity.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "figures"))
import poster_style as ps  # noqa: E402

RESULTS = REPO / "results"
OUT = RESULTS / "figures"

# (tag, panel title, subtitle). One panel per site set that has a scan.
ARMS = [
    ("utr3", "KSHV, qCLASH (Gay 2018)", "20 miRNAs · 1,260 3'UTRs · 2.98 Mb"),
    ("ebv_akata_min2_utr3", "EBV Akata, CLASH", "27 miRNAs · 82 3'UTRs · 0.26 Mb"),
    ("ebv_snu719_min2_utr3", "EBV SNU719, CLASH", "40 miRNAs · 4,866 3'UTRs · 13.5 Mb"),
]

# Series order is draw order: the baselines go down first, ours on top.
SERIES = [
    ("Random", "Random", ps.DEEMPH, 1.4, (0, (1, 2))),
    ("Seed6mer", "6mer seed", ps.CATEGORICAL[2], 1.6, (0, (5, 2))),
    ("TargetScanCnn_McGeary2019", "TargetScanCnn", ps.ACCENT_GLUON, 1.8, "-"),
    # Both TargetScan comparators belong here. They were left out while the yield tables
    # were short of them, which is how the figure came to omit context++ -- the strongest
    # comparator at a strict budget -- and made the lead look larger than it is.
    ("TargetScanS_Custom", "TargetScan Custom", ps.CATEGORICAL[4], 1.8, "-"),
    ("TargetScan7ctx", "TargetScan context++", ps.CATEGORICAL[6], 1.8, "-"),
    ("MRESeeker", "MRESeeker", ps.ACCENT_CNN, 2.2, "-"),
]


def rising(g: pd.DataFrame) -> pd.DataFrame:
    """The curve up to the fold, in order of increasing calls.

    Relaxing the threshold always finds at least as many sites, but it does not always
    make more calls: once a large share of windows pass, neighbouring runs coalesce and
    the number of distinct loci falls. Everything at or after that peak is dropped --
    it would draw the curve back on itself.
    """
    g = g.sort_values("threshold", ascending=False).reset_index(drop=True)
    return g.loc[: int(g.calls.idxmax())].sort_values("calls")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xmax", type=float, default=1000.0,
                    help="right edge, in calls per miRNA (default 1000)")
    ap.add_argument("--xmin", type=float, default=0.2,
                    help="left edge, in calls per miRNA (default 0.2). It used to be "
                         "0.5, which on KSHV is 10 calls -- just right of the point "
                         "where MRESeeker overtakes TargetScan Custom (8 calls), so the "
                         "one place a comparator leads fell off the edge of the plot.")
    ap.add_argument("--yscale", choices=("log", "linear"), default="log",
                    help="log (default) separates the strict end, where the curves differ "
                         "by an order of magnitude; linear shows the approach to the "
                         "ceiling honestly. Under log, a predictor that has found nothing "
                         "yet is off-scale rather than on the axis -- the curve starts "
                         "where it finds its first site.")
    ap.add_argument("--width", type=float, default=13.4)
    ap.add_argument("--name", default="panel_froc_yield")
    a = ap.parse_args()

    arms, missing = [], []
    for t, ti, s in ARMS:
        (arms if (RESULTS / f"viral_froc_yield_{t}.csv").exists() else missing).append(
            (t, ti, s))
    for t, _, _ in missing:
        print(f"no results/viral_froc_yield_{t}.csv -- panel left out")
    if not arms:
        sys.exit("no viral_froc_yield_*.csv in results/ -- run src/viral/froc_yield.py")

    ps.apply(10.0)
    fig, axes = plt.subplots(1, len(arms), figsize=(a.width, a.width / len(arms) * 0.82))
    axes = np.atleast_1d(axes)

    for k, ((tag, title, sub), ax) in enumerate(zip(arms, axes)):
        d = pd.read_csv(RESULTS / f"viral_froc_yield_{tag}.csv", float_precision="round_trip")
        pts = RESULTS / f"viral_froc_{tag}.csv"
        bud = pd.read_csv(pts, float_precision="round_trip") if pts.exists() else None
        P = int(d.positives.iloc[0])

        ax.axhline(P, color=ps.MUTED, lw=1.0, ls=(0, (4, 3)), zorder=2)
        ax.text(a.xmax, P, f" all {P:,} observed", ha="right", va="bottom",
                fontsize=7.5, color=ps.MUTED)

        for name, lab, col, lw, dash in SERIES:
            g = d[d.predictor == name]
            if g.empty:
                continue
            g = rising(g)
            ax.plot(g.calls_per_mirna, g.found, color=col, lw=lw, ls=dash,
                    solid_capstyle="round", zorder=4, label=lab)
            # The benchmark's own operating point, so the table and the curve are
            # visibly the same object: the 1x false-call budget of viral_froc_<tag>.csv.
            if bud is not None:
                b = bud[(bud.predictor == name) & (bud.fp_ratio == 1.0)]
                if len(b):
                    r = d[(d.predictor == name)
                          & (np.isclose(d.threshold, b.threshold.iloc[0]))]
                    if len(r):
                        ax.plot(r.calls_per_mirna, r.found, "o", ms=4.5, mfc=ps.SURFACE,
                                mec=col, mew=1.4, zorder=6)

        ax.set_xscale("log")
        ax.set_xlim(a.xmin, a.xmax)
        # Log starts at one site: a point at 0 found is not a small number on this scale,
        # it is no information, and matplotlib drops it rather than drawing it on the
        # floor. Linear keeps the true zero.
        lo, hi = (0.8, P * 2.2) if a.yscale == "log" else (0, P * 1.12)
        ax.set_yscale(a.yscale)
        ax.set_ylim(lo, hi)
        ax.grid(axis="both", lw=0.9, zorder=1)
        ax.set_axisbelow(True)
        ps.despine(ax)
        ax.set_xlabel("predicted sites per miRNA")
        if k == 0:
            ax.set_ylabel("experimentally observed sites found")
        ax.set_title(f"{title}\n{sub}", fontsize=9.5, color=ps.INK, linespacing=1.5)

        # A right-hand recall axis, because the absolute ceilings differ 100-fold
        # across the three sets and the panels are otherwise not comparable by eye.
        r = ax.twinx()
        r.set_yscale(a.yscale)
        r.set_ylim(lo / P * 100, hi / P * 100)   # the same axis, read as recall
        if a.yscale == "log":
            tk = [t for t in (0.01, 0.1, 1, 10, 100) if lo / P * 100 <= t <= hi / P * 100]
            r.set_yticks(tk)
            r.set_yticklabels([f"{t:g}%" for t in tk], fontsize=7.5)
            r.minorticks_off()
        else:
            r.set_yticks([0, 25, 50, 75, 100])
            r.set_yticklabels([f"{v}%" for v in (0, 25, 50, 75, 100)], fontsize=7.5)
        ps.despine(r, keep=())
        r.tick_params(length=0, colors=ps.MUTED)
        if k == len(arms) - 1:
            r.set_ylabel("of observed sites", fontsize=8.5, color=ps.MUTED)

    # One row under the panels. Four entries fitted inside the first panel; six do not
    # -- they would sit on top of the curves, which on a log-log yield plot climb
    # through exactly that corner.
    h, lab = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=2.2)
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, -0.04),
               ncol=len(h), handlelength=1.8, labelcolor=ps.INK_2, fontsize=8.5,
               frameon=False, columnspacing=1.8)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"{a.name}.{ext}", dpi=300 if ext == "png" else None,
                    bbox_inches="tight")
    print("wrote " + ", ".join(str(OUT / f"{a.name}.{e}") for e in ("png", "svg", "pdf")))


if __name__ == "__main__":
    main()
