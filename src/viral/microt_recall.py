#!/usr/bin/env python3
"""The one comparison against microT-CNN that shares a denominator.

The paper reports, on its 2789 viral binding sites / 2243 miRNA-gene interactions:

    1145 / 2243 interactions at score > 0.5   (51.0%)
     700 / 2243 interactions at score > 0.7   (31.2%)

Those are *interaction*-level counts: an interaction is recovered if the model scores it
above the threshold, and a miRNA-gene pair can carry several binding sites. Our per-site
recall is therefore not the matched quantity -- this script rolls site scores up to the
pair (a pair counts as recovered when **any** of its sites clears the threshold, which is
the reading most favourable to us, and the only one consistent with their site-to-pair
collapse) and prints both levels side by side.

What this does and does not establish
-------------------------------------
It *does* fix the denominator: the same 23 miRNAs, the same genes, the same loci. Earlier
the comparison was against a differently-built set and could not be quantified at all.

It does **not** make the thresholds comparable. 0.5 on microT-CNN's sigmoid and 0.5 on
MRESeeker's sigmoid are different operating points, and neither paper's FPR at its own
cutoff is known -- microT-CNN's viral evaluation has no negatives, so its FPR there is not
merely unpublished but undefined. The honest use of the numbers below is the ranking
within a column, never a cross-model subtraction. ``recall_at_fpr10``, calibrated on
held-out human data, is the only column where a cross-model comparison means anything.

    python3 src/viral/microt_recall.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
ROOT = _HERE.parent.parent

from eval_viral import D, fpr_threshold, load, thresholds  # noqa: E402

PREDICTORS = ["MRESeeker", "TargetScanCnn_McGeary2019", "Seed7mer", "Random"]

# Zacharopoulou et al., Brief Bioinform 26(1):bbae678 (2025), Results. The Figure 4 legend
# of the same paper says 2966 sites / 2331 interactions instead; the supplementary sheet
# has 2789 / 2243, which is what the Results text says, so that is what we reproduce.
MICROT = {"score > 0.5": (1145, 2243), "score > 0.7": (700, 2243)}

# How far to loosen the matched operating point, as a human-calibrated FPR budget.
FPR_SWEEP = [0.10, 0.20, 0.30, 0.40, 0.50]


def _on_set_threshold(pos: np.ndarray, neg: np.ndarray, budget: float) -> float:
    """Cutoff whose FPR on *these* negatives is at most ``budget``.

    Tie-safe, like eval_viral.fpr_threshold: take the LAST cutoff still within budget. A
    plain quantile is wrong for a coarse predictor -- Seed7mer's negatives are almost all
    0, so quantile(neg, 0.9) is 0 and ``pos >= 0`` calls everything a hit, reporting
    recall 1.0 at every budget.
    """
    fpr, _, thr = roc_curve(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])
    return float(thr[max(int(np.searchsorted(fpr, budget, side="right")) - 1, 0)])


def sweep_fpr(pos_scores, neg_scores, pair, names, on_set: bool = False) -> pd.DataFrame:
    """Recall as the matched operating point is loosened from 10% to 50% FPR.

    Each threshold is bought on held-out *human* data, so the columns are comparable
    across predictors. Three things are reported per budget, and they answer different
    questions:

    * ``recall``   -- of viral sites (and of interactions, any-site-clears).
    * ``FPR_obs``  -- the FPR actually realised on the viral twin negatives. The budget
      is spent on human data, so this is a measurement, not a restatement of the budget;
      where it comes in under budget the viral negatives are simply easier than human
      ones, and the model is being charged less than it paid for.
    * ``FDR``      -- false discovery rate on this set, ``FP / (TP + FP)``. It is NOT the
      same quantity as the budget, and it is only meaningful here because the twin sets
      are balanced 50/50 by construction. On a genome-wide screen, where true sites are
      rare, the FDR at any of these thresholds would be far worse; do not carry these
      numbers over to that setting.

    With ``on_set`` the threshold is instead the matching quantile of the *viral* negative
    scores, so the realised FPR equals the budget for every predictor. That is not a
    deployable operating point -- choosing it needs the labels -- but it is the fair
    model-vs-model comparison. It matters here: at a 10% human budget MRESeeker realises
    13.8% FPR on viral negatives while TargetScanCnn realises 8.8%, so a slice of
    MRESeeker's lead in the human-calibrated table is bought with false positives rather
    than earned. Its lead survives this correction; the point is that it has to be checked.
    """
    rows = []
    for name in names:
        pos, neg = pos_scores[name], neg_scores[name]
        for b in FPR_SWEEP:
            t = _on_set_threshold(pos, neg, b) if on_set else fpr_threshold(name, b)
            hit = pos >= t
            fp = int((neg >= t).sum())
            tp = int(hit.sum())
            rows.append({
                "predictor": name, "FPR budget": b,
                "threshold": t,
                "site recall": hit.mean(),
                "pair recall": pd.Series(hit).groupby(pair).max().mean(),
                "FPR obs": fp / len(neg),
                "FDR": fp / (tp + fp) if (tp + fp) else float("nan"),
            })
    return pd.DataFrame(rows)


def main() -> int:
    pos = pd.read_csv(ROOT / "data/viral/microt_positives.tsv", sep="\t")
    meta = pd.read_csv(ROOT / "data/viral/microt_meta.tsv", sep="\t")
    n_pos = len(pos)
    pair = (meta.mirna_name.astype(str) + "|" + meta.gene_id.astype(str)).to_numpy()
    n_pair = len(set(pair))

    print(f"microT-CNN's own viral set: {n_pos} sites, {n_pair} miRNA-gene interactions")
    print("microT-CNN reported (its own score scale, no negatives, FPR undefined):")
    for k, (a, b) in MICROT.items():
        print(f"  {k:14} {a:5}/{b} = {a / b:.3f} of interactions")
    print()

    df = load("microt_twin")
    y = df.label.to_numpy()
    pos_scores, neg_scores = {}, {}
    for name in PREDICTORS:
        f = D / f"pred_{name}_microt_twin.npy"
        if not f.exists():
            print(f"  (skipping {name}: no predictions -- run eval_viral.py predict)")
            continue
        v = np.load(f)
        pos_scores[name], neg_scores[name] = v[y == 1], v[y == 0]

    rows = []
    for name, pos in pos_scores.items():
        # The matched column is calibrated on the viral negatives, so every predictor is
        # held to the same 10% FPR *here*. Spending the budget on held-out human data
        # instead -- thresholds()["fpr10"], and the only choice available in deployment --
        # realises 13.8% FPR for MRESeeker and 8.8% for TargetScanCnn on this set, which
        # is not one operating point and must not be read as a model-vs-model comparison.
        # That variant is in the sweep CSV under calibrated_on="human".
        matched = _on_set_threshold(pos, neg_scores[name], 0.10)
        rec = {}
        for lab, t in (("@0.5", 0.5), ("@0.7", 0.7), ("@10% FPR", matched)):
            hit = pos >= t
            rec[f"site {lab}"] = hit.mean()
            # Any site of the pair clearing the threshold recovers the interaction.
            rec[f"pair {lab}"] = pd.Series(hit).groupby(pair).max().mean()
        rows.append(pd.Series(rec, name=name))

    out = pd.DataFrame(rows)
    print(out.round(3).to_string())

    # ---- the sweep -------------------------------------------------------
    sw = sweep_fpr(pos_scores, neg_scores, pair, list(pos_scores))
    print("\n\nA. Threshold bought on held-out HUMAN data (what you could actually deploy)")
    print("   FPR obs is then a measurement on the viral negatives, not the budget.\n")
    for name, g in sw.groupby("predictor", sort=False):
        print(f"  {name}")
        print(g.drop(columns=["predictor"]).round(3).to_string(index=False))
        print()

    sw2 = sweep_fpr(pos_scores, neg_scores, pair, list(pos_scores), on_set=True)
    print("\nB. Threshold set on the VIRAL negatives themselves, so every predictor spends")
    print("   exactly the same FPR here. Not deployable -- it needs the answers -- but it")
    print("   is the fair model-vs-model comparison, and it is the one to quote.\n")
    piv = sw2.pivot(index="FPR budget", columns="predictor", values="pair recall")
    print(piv[[c for c in PREDICTORS if c in piv.columns]].round(3).to_string())

    sw["calibrated_on"] = "human"
    sw2["calibrated_on"] = "viral_negatives"
    pd.concat([sw, sw2]).to_csv(ROOT / "results" / "viral_microt_fpr_sweep.csv", index=False)
    print("\nCompare down a column, not across models at a raw cutoff: only the")
    print("'@10% FPR' columns put the predictors at a matched operating point.")
    out.to_csv(ROOT / "results" / "viral_microt_recall.csv")
    print(f"wrote {ROOT}/results/viral_microt_recall.csv")
    print(f"wrote {ROOT}/results/viral_microt_fpr_sweep.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
