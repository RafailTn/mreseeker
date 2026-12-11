#!/usr/bin/env python3
"""The viral-benchmark figure: four panels, in the repo's house style.

    python3 src/viral/panel_viral.py [--width 13.4]

Reads results/viral_evaluation.csv (src/viral/eval_viral.py score) and writes
results/figures/panel_viral.{png,svg,pdf}.

(a) **twin AUC per stratum on the qCLASH chimeric reads themselves.** The result:
    positive and negative share a window, so 0.5 is no miRNA-specific signal at all.
    These sites are anchored to the reads, not to anyone's curation of them.
(b) **The same metric across five renderings of the same experiment**, which is what
    makes (a) and (c) interpretable. microT-CNN's Hyb+RNAup filtering, TarBase v9's
    export, the chimeric reads at two read-support thresholds, and human miRNAs from the
    same libraries. The TarBase bar sits at chance because its MRE coordinates miss the
    reads (5.3x a within-gene null; `null_placement.py`); the host bar is the control that
    rules out "the model cannot read viral miRNAs", and it sits *below* the viral one.
(c) **The same metric on microT-CNN's own published 2747 sites**, the only set anyone
    else has evaluated on, so the one that makes these numbers comparable to theirs.
(d) **Interaction-level recall on microT-CNN's own set**, where their published counts
    share our denominator exactly (2243 interactions). The thresholds still do not share
    a scale, which is the point the panel makes: uniform Random clears their reported
    recall at both cutoffs, so recall on positives -- all their viral evaluation reports
    -- cannot separate a good model from an indiscriminate one.

The `siteswap` / `provenance` pair is no longer plotted -- it was a control for a set that
is no longer the primary one -- but both stay in results/viral_evaluation.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "figures"))
import poster_style as ps  # noqa: E402

CSV = REPO / "results" / "viral_evaluation.csv"
OUT = REPO / "results" / "figures"
OURS = "MRESeeker"
# The primary site set: the authors' own chimeric-read calls at their own read-support
# criterion (>=2 reads). Panel (a) is the benchmark's actual answer; every other panel
# exists to say why it is believable or how it compares to what has been published.
PRIMARY = "kshv_hyb_min2_twin"

# microT-CNN, Brief Bioinform 2025 bbae678, viral results paragraph. Interaction-level
# counts on the same 2243 interactions we evaluate, so the denominator is shared -- but
# the thresholds are on their sigmoid, not ours: reference lines, never a like-for-like bar.
MICROT = {"score > 0.5": 1145 / 2243, "score > 0.7": 700 / 2243}
RECALL_CSV = REPO / "results" / "viral_microt_recall.csv"

# (dataset, label) for panel (b), in order of decreasing curation. The axis runs from
# microT-CNN's Hyb+RNAup filtering, through TarBase's export of the same experiments, to
# the authors' own chimeric-read calls at two read-support thresholds, and ends on the
# host control drawn from those same libraries. Only the last step changes which organism
# encodes the miRNA; every step before it changes only how hard the filtering was.
# `host_twin` -- the TarBase-routed host control -- is deliberately not here: six groups
# of three bars does not fit the panel, and the hybrid host control is the better matched
# of the two. It stays in results/viral_evaluation.csv.
SITESETS = [("microt_twin", "viral\ncurated"),
            ("viral_twin", "viral\nTarBase"),
            ("kshv_hyb_min2_twin", "viral\nhyb ≥2"),
            ("kshv_hyb_twin", "viral\nhyb all"),
            ("hosthyb_twin", "host\nhyb")]

STRATA = ["all", "seed_novel", "seed_shared", "seed_free", "region_3UTR", "region_CDS"]


def pick(df, dataset, stratum, predictor, col):
    r = df[(df.dataset == dataset) & (df.stratum == stratum) & (df.predictor == predictor)]
    return float(r[col].iloc[0]) if len(r) else np.nan


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--width", type=float, default=13.4)
    ap.add_argument("--name", default="panel_viral")
    a = ap.parse_args()

    if not CSV.exists():
        raise SystemExit(f"{CSV} not found; run src/viral/eval_viral.py score first")
    df = pd.read_csv(CSV)
    preds = [p for p in [OURS, "TargetScanCnn_McGeary2019", "Seed6mer", "Random"]
             if p in set(df.predictor)]
    strata = [s for s in STRATA if s in set(df.stratum)]

    ps.apply(9.5)
    height = 3.6
    fig, axes = plt.subplots(1, 4, figsize=(a.width, height))
    fig.subplots_adjust(left=0.60 / a.width, right=1 - 1.02 / a.width,
                        top=1 - 0.74 / height, bottom=1.12 / height, wspace=0.42)

    def strata_panel(ax, dataset, title, legend_ncol=4):
        """twin AUC per stratum, per predictor, for one site set.

        Shared by (a) and (c) because the only difference between them is which set the
        bars come from, and that difference is the point: (a) is the evidence as the
        experimenters recorded it, (c) is the published set everyone else has used.
        """
        n = len(strata)
        bw = 0.80 / max(n, 1)
        for j, (st, tone) in enumerate(zip(strata, ps.CATEGORICAL)):
            xs = np.arange(len(preds)) + (j - (n - 1) / 2) * bw
            v = np.array([pick(df, dataset, st, p, "twin_auc") for p in preds])
            lo = np.array([pick(df, dataset, st, p, "twin_auc_lo") for p in preds])
            hi = np.array([pick(df, dataset, st, p, "twin_auc_hi") for p in preds])
            ax.bar(xs, v, width=bw * 0.92, color=tone, edgecolor="none", zorder=3,
                   label=st)
            # 95% bootstrap CI over twin pairs. Without it a small stratum -- 3'UTR sites
            # are a few percent of some sets -- shows an eye-catching bar that is noise.
            ax.errorbar(xs, v, yerr=[np.clip(v - lo, 0, None), np.clip(hi - v, 0, None)],
                        fmt="none", ecolor=ps.INK, elinewidth=0.8, capsize=1.6, zorder=5)
        ax.axhline(0.5, color=ps.MUTED, lw=1.0, ls=(0, (4, 3)), zorder=2)
        ax.set_ylabel("twin AUC")
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_ylim(0.40, 1.0)
        ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.22), ncol=legend_ncol,
                  frameon=False, labelcolor=ps.INK_2, handlelength=1.1,
                  columnspacing=1.1, fontsize=7.5)

    # ---- (a) the result: on the chimeric reads themselves -------------------
    strata_panel(axes[0], PRIMARY,
                 "(a) on the qCLASH reads themselves\nKSHV miRNAs, ≥2 chimeric reads")

    # ---- (b) the same metric across three site sets ------------------------
    # Panel (a)'s number is not a fact about viruses until these three bars are read
    # together. microT-CNN's curated set and the raw TarBase export hold the same kind of
    # site and differ in filtering; the host set differs only in the miRNA being human.
    ax = axes[1]
    sub = [s_ for s_ in ["all", "region_3UTR", "region_CDS"] if s_ in set(df.stratum)]
    nb = len(sub)
    bw = 0.80 / max(nb, 1)
    for j, (st, tone) in enumerate(zip(sub, ps.CATEGORICAL)):
        xs = np.arange(len(SITESETS)) + (j - (nb - 1) / 2) * bw
        v = np.array([pick(df, ds, st, OURS, "twin_auc") for ds, _ in SITESETS])
        lo = np.array([pick(df, ds, st, OURS, "twin_auc_lo") for ds, _ in SITESETS])
        hi = np.array([pick(df, ds, st, OURS, "twin_auc_hi") for ds, _ in SITESETS])
        ax.bar(xs, v, width=bw * 0.92, color=tone, edgecolor="none", zorder=3, label=st)
        ax.errorbar(xs, v, yerr=[np.clip(v - lo, 0, None), np.clip(hi - v, 0, None)],
                    fmt="none", ecolor=ps.INK, elinewidth=0.8, capsize=1.6, zorder=5)
    ax.axhline(0.5, color=ps.MUTED, lw=1.0, ls=(0, (4, 3)), zorder=2)
    ax.set_xticks(np.arange(len(SITESETS)))
    ax.set_xticklabels([lab for _, lab in SITESETS])
    ax.set_ylabel("twin AUC (MRESeeker)")
    ax.set_title("(b) the TarBase export is the outlier\nMRESeeker; same experiment, five renderings",
                 fontsize=9, loc="left")
    ax.set_ylim(0.40, 1.0)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.22), ncol=3, frameon=False,
              labelcolor=ps.INK_2, handlelength=1.1, columnspacing=1.0, fontsize=7.5)

    # ---- (c) the same metric on microT-CNN's own published set --------------
    # The only set anyone else has evaluated on, so it is the one that makes our numbers
    # comparable to theirs. It is lower than (a) throughout, which is a statement about
    # the set rather than about the model: see panel (b).
    strata_panel(axes[2], "microt_twin",
                 "(c) on microT-CNN's own 2747 sites\nthe published, Hyb+RNAup-filtered set")

    # ---- (d) interaction-level recall on microT-CNN's own set --------------
    # The only comparison against the paper that shares a denominator: the same 2243
    # interactions they scored. A pair counts as recovered when any of its sites clears
    # the threshold, which is how their site list collapses to interaction counts.
    ax = axes[3]
    rec = pd.read_csv(RECALL_CSV, index_col=0)
    cols = [("pair @0.5", "@0.5"), ("pair @0.7", "@0.7"), ("pair @10% FPR", "@10% FPR")]
    m = len(cols)
    bw = 0.80 / m
    for j, ((c, lab), tone) in enumerate(zip(cols, ps.CATEGORICAL)):
        xs = np.arange(len(preds)) + (j - (m - 1) / 2) * bw
        v = [float(rec.loc[p, c]) if p in rec.index and c in rec.columns else np.nan
             for p in preds]
        ax.bar(xs, v, width=bw * 0.92, color=tone, edgecolor="none", zorder=3, label=lab)
    for lab, v in MICROT.items():
        ax.axhline(v, color=ps.DEEMPH, lw=1.0, ls=(0, (2, 2)), zorder=2)
        ax.text(1.01, v, f"microT-CNN {lab}", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=6.0, color=ps.MUTED, clip_on=False)
    ax.set_ylabel("recall on viral interactions")
    ax.set_title("(d) same 2243 interactions\nRandom clears their reported recall",
                 fontsize=9, loc="left")
    ax.set_ylim(0, 1.0)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.22), ncol=3, frameon=False,
              labelcolor=ps.INK_2, handlelength=1.1, fontsize=8)

    short = [p.split("_")[0] for p in preds]
    for k, ax in enumerate(axes):
        # Panel (b) is indexed by site set, not by predictor: leave its ticks alone.
        if k != 1:
            ax.set_xticks(range(len(preds)))
            ax.set_xticklabels(short, rotation=22, ha="right", fontsize=8.5)
            for t, name in zip(ax.get_xticklabels(), preds):
                if name == OURS:
                    t.set_fontweight("bold")
                    t.set_color(ps.INK)
        else:
            ax.tick_params(axis="x", labelsize=6.8)
        ax.grid(axis="y", zorder=0)
        ps.despine(ax)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("png", dict(dpi=400)), ("svg", {}), ("pdf", {})):
        fig.savefig(OUT / f"{a.name}.{ext}", **kw)
    plt.close(fig)
    print(f"wrote {OUT}/{a.name}.{{png,svg,pdf}}")


if __name__ == "__main__":
    main()
