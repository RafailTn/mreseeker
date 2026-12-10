"""How far from the window does usable context reach? Picks the context length L.

    python3 src/utr_context/distance_profile.py

Two readouts, both over the 150-nt base (`p150`), rows placed in a 3'UTR:

1. **Descriptive.** Canonical sites of the row's miRNA counted in fine rings by distance d from the window edge
   (d = 1 is adjacent), split 7mer-or-better / 6mer, each ring's count scored alone by twin-paired AUC on the fit
   set. The same for the matched control miRNA: the gap between them is the miRNA-specific part.

2. **Cumulative arms.** A booster on the base logit + every site count out to distance D, for
   D = 50, 100, 150, 250, 500, 1000, all. Fit on manakov_val_chr2, applied unchanged to the test sets. The D at
   which the held-out gain stops rising is the context length worth paying for: a model reading centre +/- L sees
   sites out to about d = L - 25, so **L ~ D + 25**.

Writes results/utr_context/distance_{rings,cumulative}.tsv
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, FIT_SET, NPROC, RES, STRATA, WIN, dna, sites  # noqa: E402
from evaluate import boot_idx, logit, twin_auc, twin_pairs, utr_groups  # noqa: E402

SETS = ["manakov_test", "manakov_leftout", "gse304955", "gse263552", "gse180129_HSPC", "gse180129_Kasumi1"]
RINGS = [(1, 10), (11, 20), (21, 40), (41, 50), (51, 100), (101, 150), (151, 250), (251, 500),
         (501, 1000), (1001, 10 ** 9)]
CUTS = [50, 100, 150, 250, 500, 1000, 10 ** 9]
NAMES = [f"d{a}_{b}_{k}" for a, b in RINGS for k in ("s", "w")]     # s = 7mer+, w = 6mer
NBOOT = 100
SEQ = {}


def one(task):
    tid, m, idx, w0s = task
    t = SEQ[tid]
    S = sites(t, m)
    lo = np.array([s[0] for s in S], int); hi = np.array([s[1] for s in S], int)
    strong = np.array([s[2] != "6mer" for s in S], bool)
    out = np.zeros((len(w0s), len(NAMES)))
    for i, w0 in enumerate(w0s):
        w1 = w0 + WIN
        d = np.where(hi <= w0, w0 - hi + 1, np.where(lo >= w1, lo - w1 + 1, 0))
        o = d > 0
        f = []
        for a, b in RINGS:
            r = o & (d >= a) & (d <= b)
            f += [np.sum(r & strong), np.sum(r & ~strong)]
        out[i] = f
    return idx, out


def build(s):
    d = pd.read_csv(f"{STRATA}/{s}.tsv.gz", sep="\t", usecols=["gene", "label", "p150", "noncodingRNA"],
                    low_memory=False)
    mp = pd.read_csv(f"{DATA}/map/{s}.tsv.gz", sep="\t", keep_default_na=False)
    f = pd.read_csv(f"{DATA}/feat/{s}.tsv.gz", sep="\t", usecols=["in_utr", "ctl_mirna"])
    d["m"] = d.noncodingRNA.map(dna).to_numpy(); d["ctl"] = f.ctl_mirna.to_numpy()
    d["tid"] = mp.tid.to_numpy(); d["w0"] = mp.w0.to_numpy()
    d["b150"] = logit(d.p150.to_numpy())
    d = d[f.in_utr.to_numpy()].reset_index(drop=True)
    for pre, col in (("m", "m"), ("c", "ctl")):
        M = np.zeros((len(d), len(NAMES)))
        tasks = [(tid, mi, g.index.to_numpy(), g.w0.to_numpy()) for (tid, mi), g in d.groupby(["tid", col])]
        with Pool(NPROC) as pool:
            for idx, v in pool.imap_unordered(one, tasks, chunksize=200):
                M[idx] = v
        d[[f"{pre}_{x}" for x in NAMES]] = M
    return d


def cols_upto(D, pre="m"):
    return [f"{pre}_d{a}_{b}_{k}" for a, b in RINGS if b <= D for k in ("s", "w")]


def main():
    utr = pd.read_csv(f"{DATA}/utr3.tsv.gz", sep="\t", usecols=["tid", "seq"])
    SEQ.update(zip(utr.tid, utr.seq))
    os.makedirs(RES, exist_ok=True)
    rng = np.random.default_rng(3)

    tr = build(FIT_SET)
    ip, jn, _ = twin_pairs(tr)
    print(f"fit {FIT_SET}: {len(tr)} rows, {len(ip)} twin pairs", flush=True)

    rows = []
    for a, b in RINGS:
        for k, kn in (("s", "7mer+"), ("w", "6mer")):
            r = {"d_lo": a, "d_hi": b if b < 10 ** 9 else np.nan, "site": kn}
            for pre in ("m", "c"):
                v = tr[f"{pre}_d{a}_{b}_{k}"].to_numpy()
                r[f"{pre}_mean_pos"] = v[tr.label == 1].mean()
                r[f"{pre}_mean_neg"] = v[tr.label == 0].mean()
                r[f"{pre}_twin_auc"] = twin_auc(v, ip, jn)
            r["gap"] = r["m_twin_auc"] - r["c_twin_auc"]
            rows.append(r)
    rings = pd.DataFrame(rows)
    rings.to_csv(f"{RES}/distance_rings.tsv", sep="\t", index=False, float_format="%.4f")
    pd.set_option("display.width", 220)
    print("\n== per-ring twin AUC on the fit set (m = row miRNA, c = control)")
    print(rings.round(4).to_string(index=False))

    models = {"base": None}
    for D in CUTS:
        c = cols_upto(D)
        models[D] = HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0,
            early_stopping=True, validation_fraction=0.15, random_state=0).fit(
            tr[["b150"] + c].to_numpy(), tr.label.to_numpy())
    print("cumulative models fit", flush=True)

    out = []
    for s in SETS:
        d = build(s)
        y = d.label.to_numpy(); ip, jn, ptid = twin_pairs(d)
        P = {"base": d.b150.to_numpy()}
        for D in CUTS:
            P[D] = models[D].decision_function(d[["b150"] + cols_upto(D)].to_numpy())
        G = utr_groups(d.tid.to_numpy()); gp = utr_groups(ptid)
        Ba = {D: [] for D in CUTS}; Bt = {D: [] for D in CUTS}
        for _ in range(NBOOT):
            ix = boot_idx(G, rng)
            if y[ix].min() == y[ix].max():
                continue
            a0 = average_precision_score(y[ix], P["base"][ix])
            for D in CUTS:
                Ba[D].append(average_precision_score(y[ix], P[D][ix]) - a0)
        if len(ip) > 200:
            for _ in range(NBOOT):
                sel = np.concatenate([gp[q] for q in rng.integers(len(gp), size=len(gp))])
                t0 = twin_auc(P["base"], ip[sel], jn[sel])
                for D in CUTS:
                    Bt[D].append(twin_auc(P[D], ip[sel], jn[sel]) - t0)
        a0 = average_precision_score(y, P["base"]); t0 = twin_auc(P["base"], ip, jn)
        for D in CUTS:
            r = {"set": s, "D": D if D < 10 ** 9 else "all", "L_approx": (D + 25) if D < 10 ** 9 else "UTR",
                 "n": len(d), "n_pairs": len(ip),
                 "d_auprc": average_precision_score(y, P[D]) - a0, "d_twin": twin_auc(P[D], ip, jn) - t0}
            for nm, B in (("auprc", Ba), ("twin", Bt)):
                v = np.array(B[D])
                r[f"d_{nm}_lo"], r[f"d_{nm}_hi"] = np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan)
            out.append(r)
        print(f"{s}: {len(d)} rows", flush=True)
    t = pd.DataFrame(out)
    t.to_csv(f"{RES}/distance_cumulative.tsv", sep="\t", index=False, float_format="%.5f")
    show = t.copy()
    for k in ("auprc", "twin"):
        show[k] = show.apply(lambda r: f"{r[f'd_{k}']:+.4f} [{r[f'd_{k}_lo']:+.4f},{r[f'd_{k}_hi']:+.4f}]", axis=1)
    print("\n== cumulative: sites out to distance D, over the 150-nt base")
    print(show[["set", "D", "L_approx", "auprc", "twin"]].to_string(index=False))


if __name__ == "__main__":
    main()
