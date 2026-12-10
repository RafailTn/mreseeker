"""Is the far-site signal sequence-driven, or only detection-driven?

    python3 src/utr_context/cluster_check.py

Nearby binding genuinely can make a site easier to bind (cooperativity), so a far site that coincides with
another detected chimera is not by itself an artifact. What matters is whether a far site helps when *nothing
was detected there*: that part is predictable from sequence alone and transfers to new sequence, whereas a
feature that only works on sites this dataset already found tracks coverage / expression / cluster calling.

So every canonical site of the row's miRNA more than 50 nt outside the window is labelled

  supported    it overlaps the 50-nt window of another row of the same (3'UTR, miRNA) that is a positive
  unsupported  it does not

and the two groups become separate feature blocks. Arms over the 150-nt base (`p150`):

  base         the base score
  mBC          all far sites            (the v2 `mBC` arm, for reference)
  mBC_sup      supported far sites only
  mBC_unsup    unsupported far sites only
  cBC_unsup    unsupported far sites of the matched control miRNA   (specificity)

Read it as: a clear `mBC_unsup` gain = cooperativity usable from sequence; gain only in `mBC_sup` = the
feature tracks where chimeras were detected. Reported overall and in the **solo** stratum (rows whose
(3'UTR, miRNA) has no other detected positive), where supported sites cannot exist by construction.

Each stratum is fit on rows of its own kind: over the whole population the unsupported count is slightly
anti-predictive, so a mixture-fit model carries the wrong sign into solo rows. `raw_sup` / `raw_unsup` give
the twin AUC of the bare count, which no fit can distort.

`mBC_sup` is a **diagnostic, not a usable model**: a site counts as supported only because a neighbouring row
is labelled positive, so its gain is partly label leakage. `mBC_unsup` is biased the other way - conditioning
on *absence* of a positive neighbour works against it - so a positive result there is conservative.

Writes results/utr_context/cluster_check_{counts,deltas}.tsv
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, FIT_SET, NPROC, RES, STRATA, WIN, dna, sites  # noqa: E402
from evaluate import boot_idx, logit, twin_auc, twin_pairs, utr_groups  # noqa: E402

SETS = ["manakov_test", "manakov_leftout", "gse304955", "gse263552", "gse180129_HSPC", "gse180129_Kasumi1"]
RINGS = [("B", 51, 500), ("C", 501, 10 ** 9)]
KIND = {"8mer": 0, "7mer-m8": 1, "7mer-A1": 1, "6mer": 2}
NAMES = [f"{r}_{k}" for r, _, _ in RINGS for k in ("n8", "n7", "n6")] + ["logmin7"]
NBOOT = 150
SEQ = {}
POS = {}          # (tid, miRNA) -> positive window starts


def one(task):
    """far-site features for the rows of one (3'UTR, miRNA), split supported / unsupported"""
    tid, m, idx, w0s, is_pos = task
    t = SEQ[tid]
    S = sites(t, m)
    lo = np.array([s[0] for s in S], int); hi = np.array([s[1] for s in S], int)
    kd = np.array([KIND[s[2]] for s in S], int)
    pw = POS.get((tid, m), np.empty(0, int))                    # positive window starts
    out = np.zeros((len(w0s), 2 * len(NAMES)))
    for i, w0 in enumerate(w0s):
        w1 = w0 + WIN
        d = np.where(hi <= w0, w0 - hi + 1, np.where(lo >= w1, lo - w1 + 1, 0))
        far = d > 50
        other = pw[pw != w0] if is_pos[i] else pw                # exclude the row's own window
        sup = np.zeros(len(lo), bool)
        for a in other:
            sup |= (lo < a + WIN) & (hi > a)
        for blk, sel in enumerate((far & sup, far & ~sup)):
            f = []
            for _, a, b in RINGS:
                r = sel & (d >= a) & (d <= b)
                f += [np.sum(r & (kd == 0)), np.sum(r & (kd == 1)), np.sum(r & (kd == 2))]
            strong = sel & (kd != 2)
            f.append(np.log1p(d[strong].min()) if strong.any() else np.log1p(5000))
            out[i, blk * len(NAMES):(blk + 1) * len(NAMES)] = f
    return idx, out


def build(s):
    d = pd.read_csv(f"{STRATA}/{s}.tsv.gz", sep="\t", usecols=["gene", "label", "p150"], low_memory=False)
    mi = pd.read_csv(f"{STRATA}/{s}.tsv.gz", sep="\t", usecols=["noncodingRNA"], low_memory=False)
    mp = pd.read_csv(f"{DATA}/map/{s}.tsv.gz", sep="\t", keep_default_na=False)
    f = pd.read_csv(f"{DATA}/feat/{s}.tsv.gz", sep="\t", usecols=["in_utr", "ctl_mirna"])
    d["m"] = mi.noncodingRNA.map(dna).to_numpy()
    d["ctl"] = f.ctl_mirna.to_numpy()
    d["tid"] = mp.tid.to_numpy(); d["w0"] = mp.w0.to_numpy()
    d["b150"] = logit(d.p150.to_numpy())
    d = d[f.in_utr.to_numpy()].reset_index(drop=True)

    POS.clear()
    p = d[d.label == 1]
    for (tid, m), g in p.groupby(["tid", "m"]):
        POS[(tid, m)] = g.w0.unique()
    npos = d.set_index(["tid", "m"]).index.map(lambda k: len(POS.get(k, ())))
    d["n_pos_utr_mirna"] = np.asarray(npos, int)
    # solo: no *other* detected positive for this (UTR, miRNA)
    d["solo"] = d.n_pos_utr_mirna - (d.label == 1).astype(int) == 0

    M = np.zeros((len(d), 2 * len(NAMES))); C = M.copy()
    for col, mcol in ((M, "m"), (C, "ctl")):
        tasks = [(tid, m, g.index.to_numpy(), g.w0.to_numpy(), (g.label == 1).to_numpy())
                 for (tid, m), g in d.groupby(["tid", mcol])]
        with Pool(NPROC) as pool:
            for idx, v in pool.imap_unordered(one, tasks, chunksize=200):
                col[idx] = v
    cols = [f"m_sup_{x}" for x in NAMES] + [f"m_uns_{x}" for x in NAMES]
    d[cols] = M
    d[[f"c_uns_{x}" for x in NAMES]] = C[:, len(NAMES):]
    return d


ARMS = {"base": [], "mBC": [f"m_{b}_{x}" for b in ("sup", "uns") for x in NAMES],
        "mBC_sup": [f"m_sup_{x}" for x in NAMES], "mBC_unsup": [f"m_uns_{x}" for x in NAMES],
        "cBC_unsup": [f"c_uns_{x}" for x in NAMES]}


def main():
    utr = pd.read_csv(f"{DATA}/utr3.tsv.gz", sep="\t", usecols=["tid", "seq"])
    SEQ.update(zip(utr.tid, utr.seq))
    os.makedirs(RES, exist_ok=True)
    rng = np.random.default_rng(2)

    tr = build(FIT_SET)
    cnt = [{"set": FIT_SET, "n": len(tr), "solo_frac": tr.solo.mean(),
            "sup_sites_per_row": tr[[f"m_sup_{x}" for x in NAMES if x != "logmin7"]].to_numpy().sum(1).mean(),
            "uns_sites_per_row": tr[[f"m_uns_{x}" for x in NAMES if x != "logmin7"]].to_numpy().sum(1).mean()}]
    def fit_arms(x):
        return {a: None if a == "base" else HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0,
            early_stopping=True, validation_fraction=0.15, random_state=0).fit(
            x[["b150"] + c].to_numpy(), x.label.to_numpy()) for a, c in ARMS.items()}

    # the solo stratum needs its own fit: over all rows the unsupported count is slightly ANTI-predictive
    # (positives sit in UTRs whose other sites were detected), so a model fit on the mixture carries the
    # wrong sign into solo rows and reports a spurious null there.
    models = {"all": fit_arms(tr), "solo": fit_arms(tr[tr.solo].reset_index(drop=True))}
    print(f"fit {FIT_SET}: {len(tr)} rows, solo {tr.solo.mean():.1%} "
          f"({tr.solo.sum()} rows for the solo-fit models)", flush=True)

    rows = []
    for s in SETS:
        d = build(s)
        cnt.append({"set": s, "n": len(d), "solo_frac": d.solo.mean(),
                    "sup_sites_per_row": d[[f"m_sup_{x}" for x in NAMES if x != "logmin7"]].to_numpy().sum(1).mean(),
                    "uns_sites_per_row": d[[f"m_uns_{x}" for x in NAMES if x != "logmin7"]].to_numpy().sum(1).mean()})
        for strat in ("all", "solo"):
            P = {a: (d.b150.to_numpy() if m is None else m.decision_function(d[["b150"] + ARMS[a]].to_numpy()))
                 for a, m in models[strat].items()}
            k = np.ones(len(d), bool) if strat == "all" else d.solo.to_numpy()
            x = d[k].reset_index(drop=True)
            if x.label.nunique() < 2 or len(x) < 500:
                continue
            Q = {a: p[k] for a, p in P.items()}
            y = x.label.to_numpy(); ip, jn, ptid = twin_pairs(x)
            # model-free: does the bare count discriminate within a twin pair? (immune to a bad fit)
            raw = {f"raw_{nm}": twin_auc(x[[f"m_{b}_{z}" for z in NAMES if z != "logmin7"]].to_numpy().sum(axis=1),
                                         ip, jn)
                   for nm, b in (("sup", "sup"), ("unsup", "uns"))}
            G = utr_groups(x.tid.to_numpy())
            B = {a: [] for a in ARMS if a != "base"}
            for _ in range(NBOOT):
                ix = boot_idx(G, rng)
                yb = y[ix]
                if yb.min() == yb.max():
                    continue
                a0, r0 = average_precision_score(yb, Q["base"][ix]), roc_auc_score(yb, Q["base"][ix])
                for a in B:
                    B[a].append((average_precision_score(yb, Q[a][ix]) - a0,
                                 roc_auc_score(yb, Q[a][ix]) - r0))
            Tw = {a: [] for a in B}
            if len(ip) > 200:
                gp = utr_groups(ptid)
                for _ in range(NBOOT):
                    sel = np.concatenate([gp[q] for q in rng.integers(len(gp), size=len(gp))])
                    t0 = twin_auc(Q["base"], ip[sel], jn[sel])
                    for a in Tw:
                        Tw[a].append(twin_auc(Q[a], ip[sel], jn[sel]) - t0)
            for a in B:
                r = {"set": s, "stratum": strat, "arm": a, "n": len(x), "n_pairs": len(ip), **raw}
                for j, nm in enumerate(("auprc", "auroc")):
                    v = np.array([q[j] for q in B[a]])
                    base = average_precision_score(y, Q["base"]) if nm == "auprc" else roc_auc_score(y, Q["base"])
                    full = average_precision_score(y, Q[a]) if nm == "auprc" else roc_auc_score(y, Q[a])
                    r[f"d_{nm}"] = full - base
                    r[f"d_{nm}_lo"], r[f"d_{nm}_hi"] = np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan)
                v = np.array(Tw[a])
                r["d_twin"] = twin_auc(Q[a], ip, jn) - twin_auc(Q["base"], ip, jn)
                r["d_twin_lo"], r["d_twin_hi"] = np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan)
                rows.append(r)
        print(f"{s}: {len(d)} rows, solo {d.solo.mean():.1%}", flush=True)

    pd.DataFrame(cnt).to_csv(f"{RES}/cluster_check_counts.tsv", sep="\t", index=False, float_format="%.4f")
    t = pd.DataFrame(rows)
    t.to_csv(f"{RES}/cluster_check_deltas.tsv", sep="\t", index=False, float_format="%.5f")
    pd.set_option("display.width", 220)
    print("\n== counts")
    print(pd.DataFrame(cnt).round(4).to_string(index=False))
    show = t.copy()
    for k in ("auprc", "auroc", "twin"):
        show[k] = show.apply(lambda r: f"{r[f'd_{k}']:+.4f} [{r[f'd_{k}_lo']:+.4f},{r[f'd_{k}_hi']:+.4f}]", axis=1)
    print("\n== deltas over the 150-nt base (95% CI over 3'UTRs)")
    print(show[["set", "stratum", "arm", "n", "n_pairs", "auprc", "auroc", "twin"]].to_string(index=False))
    print("\n== model-free: twin AUC of the bare far-site count (0.5 = no miRNA-specific signal)")
    print(t[["set", "stratum", "n_pairs", "raw_sup", "raw_unsup"]].drop_duplicates()
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
