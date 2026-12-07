#!/usr/bin/env python3
"""
Published miRBench predictors against MRESeeker on all eight test sets, original 50-nt windows.

panel_benchmark_saec.py extended along the dataset axis with three more chimeric eCLIP cell-line sets
(SUM159PT, HSPC, Kasumi-1). Windows are as built: no re-centring, no row removal.

Inputs (tracked, so the panel redraws without the data):
  results/mirbench_orig_evaluation.csv     published predictors (src/figures/mirbench_orig_eval.py)
  results/mreseeker_orig_evaluation.csv    MRESeeker = cnn_checkpoints/mreseeker.pt (src/figures/mreseeker_orig_eval.py)

    python3 src/figures/panel_benchmark_orig.py [--width 7.6]

Writes results/figures/panel_benchmark_orig.{png,svg,pdf} and copies the PNG to data/ for the README.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import poster_style as ps  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "figures"
MEASURED = REPO / "results" / "mirbench_orig_evaluation.csv"
OURS_CSV = REPO / "results" / "mreseeker_orig_evaluation.csv"
README_PNG = REPO / "data" / "panel_benchmark_orig.png"

MIRBENCH = ["miRBenchCNN_Manakov", "TargetScanCnn_McGeary2019", "Random"]
OURS = "MRESeeker"

# file stem -> label; the miRBench sets first, then the four cell lines that are not in miRBench
SETS = {
    "klimentova_test": "Klimentova test",
    "hejret_test": "Hejret test",
    "manakov_test": "Manakov test",
    "manakov_leftout": "Manakov leftout",
    "gse304955": "SAEC",
    "gse263552": "SUM159PT",
    "gse180129_HSPC": "HSPC",
    "gse180129_Kasumi1": "Kasumi-1",
}
TONES = ps.CATEGORICAL  # one hue per test set, fixed order


def measured() -> dict[str, tuple[float, ...]]:
    if not MEASURED.exists():
        raise SystemExit(f"{MEASURED} not found; run src/figures/mirbench_orig_eval.py first")
    df = pd.read_csv(MEASURED)
    out = {}
    for name in MIRBENCH:
        row = dict(zip(df[df.predictor == name].dataset, df[df.predictor == name].average_precision))
        missing = [s for s in SETS if not np.isfinite(row.get(s, np.nan))]
        if missing:
            raise SystemExit(f"{name}: no average precision for {missing} in {MEASURED}")
        out[name] = tuple(float(row[s]) for s in SETS)
    return out


def ours() -> tuple[float, ...]:
    if not OURS_CSV.exists():
        raise SystemExit(f"{OURS_CSV} not found; run src/figures/mreseeker_orig_eval.py first")
    row = pd.read_csv(OURS_CSV).set_index("dataset").average_precision
    return tuple(float(row[s]) for s in SETS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--width", type=float, default=7.6)
    ap.add_argument("--name", default="panel_benchmark_orig")
    a = ap.parse_args()

    data = {OURS: ours(), **measured()}
    order = sorted(data, key=lambda k: -float(np.mean(data[k])))

    ps.apply(9.5)
    height = 4.4
    fig, ax = plt.subplots(figsize=(a.width, height))
    fig.subplots_adjust(left=0.62 / a.width, right=1 - 0.62 / a.width, top=1 - 0.62 / height, bottom=1.30 / height)

    n = len(SETS)
    bw = 0.80 / n
    for j, (lab, tone) in enumerate(zip(SETS.values(), TONES)):
        xs = np.arange(len(order)) + (j - (n - 1) / 2) * bw
        ax.bar(xs, [data[k][j] for k in order], width=bw * 0.92, color=tone, edgecolor="none", zorder=3, label=lab)
    for i, k in enumerate(order):
        if k == OURS:
            ax.axvspan(i - 0.5, i + 0.5, color=ps.FILL, zorder=1)

    ax.axhline(0.5, color=ps.MUTED, lw=1.0, ls=(0, (4, 3)), zorder=2)
    ax.text(1.015, 0.5, "chance", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8,
            color=ps.MUTED, clip_on=False)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=24, ha="right", fontsize=9)
    for t, k in zip(ax.get_xticklabels(), order):
        if k == OURS:
            t.set_fontweight("bold")
            t.set_color(ps.INK)
    lo = min(min(v) for v in data.values())
    ax.set_ylim(min(0.45, lo - 0.02), 1.0)
    ax.set_ylabel("average precision")
    ax.grid(axis="y", zorder=0)
    ps.despine(ax)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=4, frameon=False, labelcolor=ps.INK_2,
              handlelength=1.1, columnspacing=1.4, fontsize=8.5)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("png", dict(dpi=400)), ("svg", {}), ("pdf", {})):
        fig.savefig(OUT / f"{a.name}.{ext}", **kw)
    plt.close(fig)
    shutil.copyfile(OUT / f"{a.name}.png", README_PNG)
    print(f"wrote {OUT}/{a.name}.{{png,svg,pdf}} and {README_PNG}")
    print(f"  {'':<28}" + "".join(f"{s:>16}" for s in SETS.values()))
    for k in order:
        print(f"  {k:<28}" + "".join(f"{v:>16.4f}" for v in data[k]))


if __name__ == "__main__":
    main()
