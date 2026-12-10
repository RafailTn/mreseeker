"""Do 3'UTR context features add anything over the 50-nt (N2X) or 150-nt base score?

    python3 src/utr_context/evaluate.py

Rows: only those placed in a 3'UTR (build_utr.py). A gradient-boosted model is fit on manakov_val_chr2 (no base
model trained on it) with the base logit plus one feature group, then applied unchanged to every test set and
to the Expt8 occupancy windows.

Arms (features added to the base logit):
  base     nothing (the base score itself)
  U        miRNA-independent UTR features  (identical within a twin pair)
  mA       row-miRNA sites 1-50 nt from the window (what a 150-nt window sees) + near40
  mBC      row-miRNA sites >50 nt from the window (rings B, C) + logmin7_BC: nothing a 150-nt window sees
  mAll     U + all row-miRNA site features
  cAll     U + the same site features for the matched control miRNA   (specificity control)

Metrics per set: auPRC, AUROC, twin-paired AUC (positive vs negative on the identical window: only
miRNA-specific signal can move it). Deltas vs base with 95% bootstrap CIs, resampling 3'UTRs (200 reps).
Occupancy (Expt8, both bases; 150-nt score from eval_win_v2/150/pred_w150_occupancy.tsv): mean over miR-1 /
miR-124 of Spearman(score, gain) on input-gated windows.

Writes results/utr_context/: eval.tsv, deltas.tsv, occupancy.tsv, feature_twin_auc.tsv
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, FIT_SET, N2X, OCC, RES, ROOT, STRATA, TEST_SETS  # noqa: E402
from features import MFEAT, UFEAT  # noqa: E402

A_F = [f for f in MFEAT if f.startswith("A_")] + ["near40"]
BC_F = [f for f in MFEAT if f[:2] in ("B_", "C_")] + ["logmin7_BC"]
ARMS = {"base": [], "U": UFEAT, "mA": [f"m_{f}" for f in A_F], "mBC": [f"m_{f}" for f in BC_F],
        "mAll": UFEAT + [f"m_{f}" for f in MFEAT], "cAll": UFEAT + [f"c_{f}" for f in MFEAT]}
NBOOT = 200
OCC150 = f"{ROOT}/data/relabel/noise/eval_win_v2/150/pred_w150_occupancy.tsv"   # base 150-nt, row-aligned
EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def load(s):
    if s == "occupancy":
        d = pd.read_csv(OCC, sep="\t", usecols=["which", "input_gate", "gain", "gene"])
        d["n2x"] = np.mean([logit(np.load(f"{x}/pred_occupancy.npy")) for x in N2X], axis=0)
        w = pd.read_csv(OCC150, sep="\t", usecols=["site_id", "interaction_probability"])
        d["b150"] = logit(w.interaction_probability.to_numpy())
    else:
        d = pd.read_csv(f"{STRATA}/{s}.tsv.gz", sep="\t", usecols=["gene", "label", "p150"], low_memory=False)
        d["n2x"] = np.mean([logit(np.load(f"{x}/pred_{s}.npy")) for x in N2X], axis=0)
        d["b150"] = logit(d.p150.to_numpy())
    f = pd.read_csv(f"{DATA}/feat/{s}.tsv.gz", sep="\t")
    mp = pd.read_csv(f"{DATA}/map/{s}.tsv.gz", sep="\t", keep_default_na=False)
    d = pd.concat([d, f], axis=1)
    d["tid"] = mp.tid.to_numpy()
    return d[d.in_utr].reset_index(drop=True)


def twin_pairs(d):
    x = d.assign(i=np.arange(len(d)))
    pr = x[x.label == 1][["gene", "i", "tid"]].merge(x[x.label == 0][["gene", "i"]], on="gene", suffixes=("_p", "_n"))
    return pr.i_p.to_numpy(), pr.i_n.to_numpy(), pr.tid.to_numpy()


def twin_auc(p, ip, jn):
    a, b = p[ip], p[jn]
    return float(np.mean((a > b) + 0.5 * (a == b))) if len(ip) else np.nan


def metrics(y, p, ip, jn):
    return {"auprc": average_precision_score(y, p), "auroc": roc_auc_score(y, p), "twin_auc": twin_auc(p, ip, jn)}


def utr_groups(tids):
    _, inv = np.unique(tids, return_inverse=True)
    return np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])


def boot_idx(groups, rng):
    """cluster bootstrap over 3'UTRs: row indices of a resample"""
    return np.concatenate([groups[k] for k in rng.integers(len(groups), size=len(groups))])


def fit(d, base, cols):
    X = d[[base] + cols].to_numpy()
    m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200,
                                       l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
                                       random_state=0)
    return m.fit(X, d.label.to_numpy())


def score(m, d, base, cols):
    return d[base].to_numpy() if m is None else m.decision_function(d[[base] + cols].to_numpy())


def main():
    os.makedirs(RES, exist_ok=True)
    rng = np.random.default_rng(1)
    tr = load(FIT_SET)
    print(f"fit set {FIT_SET}: {len(tr)} placed rows, {tr.label.mean():.3f} positive", flush=True)

    # 1. descriptive: each site feature alone, twin AUC on the fit set (real miRNA vs control miRNA)
    ip, jn, _ = twin_pairs(tr)
    rows = []
    for f in MFEAT:
        r = {"feature": f}
        for pre in ("m", "c"):
            v = tr[f"{pre}_{f}"].to_numpy() * (-1 if f.startswith("logmin7") else 1)
            r[f"{pre}_mean_pos"] = tr.loc[tr.label == 1, f"{pre}_{f}"].mean()
            r[f"{pre}_mean_neg"] = tr.loc[tr.label == 0, f"{pre}_{f}"].mean()
            r[f"{pre}_twin_auc"] = twin_auc(v, ip, jn)
        rows.append(r)
    pd.DataFrame(rows).to_csv(f"{RES}/feature_twin_auc.tsv", sep="\t", index=False, float_format="%.4f")
    print(pd.DataFrame(rows).round(4).to_string(index=False), flush=True)

    models = {(b, a): (None if a == "base" else fit(tr, b, cols)) for b in ("n2x", "b150") for a, cols in ARMS.items()}
    print("models fit", flush=True)

    ev, dl = [], []
    for s in TEST_SETS:
        d = load(s)
        y = d.label.to_numpy(); ip, jn, ptid = twin_pairs(d)
        P = {k: score(m, d, k[0], ARMS[k[1]]) for k, m in models.items()}
        for (b, a), p in P.items():
            ev.append({"set": s, "base": b, "arm": a, "n": len(d), "pos": int(y.sum()), "n_pairs": len(ip),
                       **metrics(y, p, ip, jn)})
        # bootstrap deltas vs base (same resample for every arm)
        tid = d.tid.to_numpy(); G = utr_groups(tid)
        B = {k: [] for k in P if k[1] != "base"}
        for _ in range(NBOOT if len(d) > 2000 else 0):
            ix = boot_idx(G, rng)
            yb = y[ix]
            if yb.min() == yb.max():
                continue
            for (b, a) in B:
                p, p0 = P[(b, a)][ix], P[(b, "base")][ix]
                B[(b, a)].append((average_precision_score(yb, p) - average_precision_score(yb, p0),
                                  roc_auc_score(yb, p) - roc_auc_score(yb, p0)))
        # twin AUC deltas: bootstrap over UTRs of the pairs
        ut, inv = np.unique(ptid, return_inverse=True)
        Tw = {k: [] for k in B}
        if len(ip) > 200:
            groups = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
            for _ in range(NBOOT):
                sel = np.concatenate([groups[k] for k in rng.integers(len(ut), size=len(ut))])
                for (b, a) in Tw:
                    Tw[(b, a)].append(twin_auc(P[(b, a)], ip[sel], jn[sel]) - twin_auc(P[(b, "base")], ip[sel], jn[sel]))
        for (b, a) in B:
            r = {"set": s, "base": b, "arm": a}
            full = metrics(y, P[(b, a)], ip, jn); full0 = metrics(y, P[(b, "base")], ip, jn)
            for j, k in enumerate(("auprc", "auroc")):
                v = np.array([x[j] for x in B[(b, a)]])
                r[f"d_{k}"] = full[k] - full0[k]
                r[f"d_{k}_lo"], r[f"d_{k}_hi"] = (np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan))
            v = np.array(Tw[(b, a)])
            r["d_twin"] = full["twin_auc"] - full0["twin_auc"]
            r["d_twin_lo"], r["d_twin_hi"] = (np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan))
            dl.append(r)
        print(f"{s}: {len(d)} rows, {len(ip)} twin pairs", flush=True)
    ev = pd.DataFrame(ev); dl = pd.DataFrame(dl)
    ev.to_csv(f"{RES}/eval.tsv", sep="\t", index=False, float_format="%.5f")
    dl.to_csv(f"{RES}/deltas.tsv", sep="\t", index=False, float_format="%.5f")

    # occupancy (Expt8): label-free
    o = load("occupancy")
    o = o[o.input_gate.astype(str) == "True"].reset_index(drop=True)
    G = utr_groups(o.tid.to_numpy())
    W = {w: (o.which == w).to_numpy() for w in ("miR1", "miR124")}
    gain = o.gain.to_numpy()

    def rho(p, ix=None):
        ix = np.arange(len(o)) if ix is None else ix
        return np.mean([stats.spearmanr(p[ix][W[w][ix]], gain[ix][W[w][ix]])[0] for w in W])

    P = {k: score(m, o, k[0], ARMS[k[1]]) for k, m in models.items()}
    boots = {k: [] for k in P if k[1] != "base"}
    for _ in range(NBOOT):
        ix = boot_idx(G, rng)
        r0 = {b: rho(P[(b, "base")], ix) for b in ("n2x", "b150")}
        for k in boots:
            boots[k].append(rho(P[k], ix) - r0[k[0]])
    rows = []
    for (b, a), p in P.items():
        r = {"base": b, "arm": a, "n": len(o), "n_miR1": int(W["miR1"].sum()), "rho_within": rho(p)}
        if a != "base":
            r["d_rho"] = r["rho_within"] - rho(P[(b, "base")])
            r["d_rho_lo"], r["d_rho_hi"] = np.percentile(boots[(b, a)], [2.5, 97.5])
        rows.append(r)
    pd.DataFrame(rows).to_csv(f"{RES}/occupancy.tsv", sep="\t", index=False, float_format="%.5f")

    pd.set_option("display.width", 250)
    print("\n== deltas vs base (95% CI over 3'UTRs)")
    show = dl.copy()
    for k in ("auprc", "auroc", "twin"):
        show[k] = show.apply(lambda r: f"{r[f'd_{k}']:+.4f} [{r[f'd_{k}_lo']:+.4f},{r[f'd_{k}_hi']:+.4f}]", axis=1)
    print(show[["set", "base", "arm", "auprc", "auroc", "twin"]].to_string(index=False))
    print("\n== occupancy (Expt8, within-miRNA Spearman)")
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
