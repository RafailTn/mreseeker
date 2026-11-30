#!/usr/bin/env python3
"""Seed matches in the +-50 nt flanks of the 50-nt MRE windows (data/mre150 tables).

    python3 src/flank_seeds/flank_stats.py

Per set x in-window class (canonical = 7mer2-8 or 6mer2-7 of the assigned miRNA inside the 50-nt
window, non-canonical = neither) x label:
  - rows with >=1 flank seed (6mer2-7 or offset-6mer 3-8; overlapping hits of the two = one site);
  - upstream (5', gene150[:50]) vs downstream (3', gene150[-50:]) in mRNA sense: rows with sites
    only up / only down / both, total sites per side, share downstream and a two-sided binomial
    test of sites up vs down (null 0.5; flanks are equal length);
  - distance from the window = nt between the site and the window edge (0 = adjacent); for the
    nearest site per row and for all sites per side. Uniform placement gives a mean of ~22 nt.
Writes results/flank_seeds/seed_flank_by_class.tsv and seed_flank_distance.tsv: for seed-less and all non-canonical
rows, the share of positives / negatives with a flank seed per side and distance bin, and their ratio.
"""
import os
import sys

import numpy as np
import pandas as pd
from multiprocessing import Pool

from scipy.stats import binomtest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MRE150 as D, NPROC, RES, rc  # noqa: E402

SETS = {"manakov_train": ["manakov_train_nochr2", "manakov_val_chr2"], "manakov_test": None,
        "manakov_leftout": None, "gse304955": None, "gse263552": None, "gse180129_HSPC": None,
        "gse180129_Kasumi1": None, "hejret_train": None, "hejret_test": None, "klimentova_test": None}
F, W = 50, 50


def hits(s, k):
    out, i = [], s.find(k)
    while i >= 0:
        out.append(i); i = s.find(k, i + 1)
    return out


def flank_sites(t150, m):
    """-> (upstream gaps, downstream gaps); gap = nt between site and window edge"""
    s6, o6 = rc(m[1:7]), rc(m[2:8])      # 6mer2-7; offset 6mer3-8 (sits 1 nt 3' of it on target)
    up, dn = t150[:F], t150[-F:]
    res = []
    for seq in (up, dn):
        # site start on the target, merging a 3-8 hit at p with a 2-7 hit at p+1 (same 7mer)
        st = sorted(set(hits(seq, s6)) | {p + 1 for p in hits(seq, o6)})
        merged = []
        for p in st:
            if not merged or p - merged[-1] > 1:
                merged.append(p)
        res.append(merged)
    upg = [F - (p + 6) for p in res[0]]   # site occupies p..p+5 (p-1 for an offset-only hit)
    dng = res[1]                          # site starts p nt after the window end
    upg = [max(0, g) for g in upg]
    return upg, dng


WC = {("A", "T"), ("T", "A"), ("G", "C"), ("C", "G")}
GU = {("G", "T"), ("T", "G")}            # (miRNA nt, target nt)
_VAR = {}


def variants(m):
    """one-deviation versions of the 7mer2-8 site (target sense) -> {kmer: (type, s_offset)};
    s_offset = index of the nt opposite miRNA nt 8 within the k-mer (anchor for 3' pairing)"""
    if m in _VAR:
        return _VAR[m]
    site = rc(m[1:8])                    # site[i] pairs miRNA nt 8-i; i=6 is nt 2, i=0 is nt 8
    v = {}
    for i in range(0, 6):                # nt 8..3 (nt 2 deviation = offset-6mer, nt 8 = 6mer)
        if i == 0:
            continue                     # nt 8 deviation leaves a 6mer2-7 (canonical)
        mi = m[7 - i]
        for b in "ACGT":
            if b == site[i]:
                continue
            k = site[:i] + b + site[i + 1:]
            typ = "seed_GU" if (mi, b) in GU else "seed_mm"
            if k not in v or (typ == "seed_GU"):
                v[k] = (typ, 0)
    for i in range(1, 7):                # target bulge: extra nt between site[i-1] and site[i]
        for b in "ACGT":
            v.setdefault(site[:i] + b + site[i:], ("seed_bulge", 0))
    for i in range(1, 6):                # miRNA bulge: one interior miRNA nt (3..7) unpaired
        v.setdefault(site[:i] + site[i + 1:], ("seed_bulge", 0))
    _VAR[m] = v
    return v


def win_class(t, m):
    """in-window class of the assigned miRNA (hierarchical)"""
    if rc(m[1:8]) in t or rc(m[1:7]) in t:
        return "canonical"
    if rc(m[2:8]) in t:
        return "nc_offset6mer"
    for k in range(2, 6):                # >= 11 contiguous WC to nt 3-13 ... 6-16 (centred, Shin 2010)
        if len(m) >= k + 11 and rc(m[k:k + 11]) in t:
            return "nc_centred"
    v = variants(m)
    best, comp = None, False
    p3 = rc(m[12:16]) if len(m) >= 16 else None   # miRNA nt 13-16
    order = {"seed_GU": 0, "seed_mm": 1, "seed_bulge": 2}
    for L in (6, 7, 8):
        for s in range(len(t) - L + 1):
            h = v.get(t[s:s + L])
            if h is None:
                continue
            if best is None or order[h[0]] < order[best]:
                best = h[0]
            # 3' pairing: nt 13-16 4mer WC upstream of the site; for a 0-nt loop nt 16 sits at s-8;
            # allow loop offsets -2..+5
            if p3 and not comp:
                lo, hi = max(0, s - 13), max(0, s - 6)
                comp = p3 in t[lo:hi + 4]
    if best is None:
        return "nc_seedless"
    return "nc_compensatory" if comp else "nc_" + best


CLASSES = ["canonical", "noncanonical_all", "nc_offset6mer", "nc_centred", "nc_compensatory",
           "nc_seed_GU", "nc_seed_mm", "nc_seed_bulge", "nc_seedless"]


def row_info(a):
    g, g150, m = a
    up, dn = flank_sites(g150, m)
    return win_class(g, m), up, dn


def load(name, parts):
    cols = ["gene", "gene150", "noncodingRNA", "label"]
    fs = parts or [name]
    d = pd.concat([pd.read_csv(f"{D}/{p}.tsv", sep="\t", usecols=cols, low_memory=False) for p in fs],
                  ignore_index=True)
    for c in ("gene", "gene150", "noncodingRNA"):
        d[c] = d[c].astype(str).str.upper().str.replace("U", "T")
    return d


def q(v, p):
    return np.percentile(v, p) if len(v) else np.nan


def summarize(x):
    n = len(x)
    up, dn = x.up, x.dn
    nu, nd = up.str.len(), dn.str.len()
    has = (nu + nd) > 0
    near = [min(a + b) for a, b in zip(up[has], dn[has])]
    near_side = ["both_eq" if (a and b and min(a) == min(b)) else ("up" if a and (not b or min(a) < min(b)) else "down")
                 for a, b in zip(up[has], dn[has])]
    su, sd = int(nu.sum()), int(nd.sum())
    allu = [g for l in up for g in l]; alld = [g for l in dn for g in l]
    ns = pd.Series(near_side)
    return dict(
        n=n, n_flank=int(has.sum()), frac_flank=has.mean() if n else np.nan,
        rows_up_only=int(((nu > 0) & (nd == 0)).sum()), rows_down_only=int(((nu == 0) & (nd > 0)).sum()),
        rows_both=int(((nu > 0) & (nd > 0)).sum()),
        sites_up=su, sites_down=sd, share_down=sd / (su + sd) if su + sd else np.nan,
        binom_p=binomtest(sd, su + sd, 0.5).pvalue if su + sd else np.nan,
        nearest_up=int((ns == "up").sum()), nearest_down=int((ns == "down").sum()),
        mean_dist_nearest=np.mean(near) if near else np.nan,
        q1_dist_nearest=q(near, 25), median_dist_nearest=q(near, 50), q3_dist_nearest=q(near, 75),
        mean_dist_up=np.mean(allu) if allu else np.nan, q1_dist_up=q(allu, 25), median_dist_up=q(allu, 50),
        q3_dist_up=q(allu, 75),
        mean_dist_down=np.mean(alld) if alld else np.nan, q1_dist_down=q(alld, 25),
        median_dist_down=q(alld, 50), q3_dist_down=q(alld, 75))


EDGES = [0, 5, 10, 15, 20, 30, 40, 45]               # distance bins (nt from the window edge)


def distance_bins(name, d):
    """share of rows with >= 1 flank seed per side x distance bin, positives against negatives"""
    out = []
    for grp, m in [("nc_seedless", d.cls == "nc_seedless"), ("noncanonical_all", d.grp == "noncanonical_all")]:
        for side, col in [("up", "up"), ("down", "dn")]:
            for lo, hi in zip(EDGES[:-1], EDGES[1:]):
                hit = d.loc[m, col].map(lambda v: any(lo <= g < hi for g in v)).to_numpy()
                y = d.loc[m, "label"].to_numpy() == 1
                p, n = hit[y].mean(), hit[~y].mean()
                out.append(dict(set=name, cls=grp, side=side, dist=f"{lo}-{hi - 1}", n_pos_with=int(hit[y].sum()),
                                n_neg_with=int(hit[~y].sum()), rate_pos=p, rate_neg=n, enrich=p / n if n else np.nan))
    return out


def main():
    rows, dist = [], []
    for name, parts in SETS.items():
        d = load(name, parts)
        pairs = list(zip(d.gene, d.gene150, d.noncodingRNA))
        with Pool(NPROC) as pool:
            res = pool.map(row_info, pairs, chunksize=2000)
        d["cls"] = [r[0] for r in res]
        d["up"] = pd.Series([r[1] for r in res], index=d.index)
        d["dn"] = pd.Series([r[2] for r in res], index=d.index)
        d["grp"] = np.where(d.cls == "canonical", "canonical", "noncanonical_all")
        dist += distance_bins(name, d)
        for y, xy in d.groupby("label"):
            lab = "pos" if y == 1 else "neg"
            for c in CLASSES:
                x = xy[xy.cls == c] if c not in ("noncanonical_all",) else xy[xy.grp == c]
                if len(x):
                    rows.append(dict(set=name, cls=c, label=lab, share_of_label=len(x) / len(xy), **summarize(x)))
        print(name, len(d), d.groupby("label").cls.value_counts(normalize=True).round(3).to_dict(), flush=True)
    t = pd.DataFrame(rows)
    t["_o"] = t.cls.map({c: i for i, c in enumerate(CLASSES)})
    t = t.sort_values(["set", "label", "_o"], kind="stable").drop(columns="_o")
    t["set"] = pd.Categorical(t.set, list(SETS)); t = t.sort_values(["set", "label"], kind="stable")
    os.makedirs(RES, exist_ok=True)
    out = f"{RES}/seed_flank_by_class.tsv"
    with open(out, "w") as fh:
        fh.write("# Seed matches (6mer2-7 or offset-6mer3-8 of the assigned miRNA) in the +-50 nt genomic flanks\n"
                 "# of the 50-nt MRE window, by in-window class (canonical = 7mer2-8/6mer2-7 inside the window)\n"
                 "# and label. up = 5' flank, down = 3' flank (mRNA sense). dist = nt between site and window\n"
                 "# edge (0 = adjacent, +-1 nt for offset-6mer-only sites; uniform placement: mean ~22, quartiles ~11/22/33);\n"
                 "# q1/median/q3 = 25th/50th/75th percentiles. share_down/binom_p: all flank sites, null 0.5.\n"
                 "# nearest_up/down: side of each row's nearest flank site. share_of_label: share of the set's\n"
                 "# positives (or negatives) in that class.\n"
                 "# In-window classes (first match wins): canonical (7mer2-8/6mer2-7); nc_offset6mer (nt 3-8);\n"
                 "# nc_centred (>=11 contiguous WC pairs within miRNA nt 3-16); nc_compensatory (7mer2-8 with one\n"
                 "# G:U, mismatch or single-nt bulge at nt 3-7 AND WC pairing of miRNA nt 13-16 upstream of it,\n"
                 "# loop offset -2..+5 nt); nc_seed_GU / nc_seed_mm / nc_seed_bulge (that imperfect seed without the\n"
                 "# 3' pairing); nc_seedless (none of these). noncanonical_all = all nc_* pooled. Sequence rules,\n"
                 "# not thermodynamics; one-deviation seeds also occur by chance (see the negatives' shares).\n"
                 "# Source: src/flank_seeds/flank_stats.py\n")
        t.to_csv(fh, sep="\t", index=False, float_format="%.4g")
    pd.DataFrame(dist).to_csv(f"{RES}/seed_flank_distance.tsv", sep="\t", index=False, float_format="%.4g")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
