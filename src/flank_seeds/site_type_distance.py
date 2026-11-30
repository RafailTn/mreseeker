#!/usr/bin/env python3
"""Seed-site enrichment by site type x distance from the 50-nt core, with a miscognate control.

Rows: Manakov test (all) + 400k random Manakov train rows (v7 tables), genomic flanks +-500 nt
(mRNA sense, build_mre150.extend). For the paired miRNA and for a control miRNA (different family,
same seed nt2-8 GC count, drawn per row from the miRNAs of the same table), every site is typed:
  8mer (nt2-8 + A1) > 7mer-m8 > 7mer-A1 > 6mer (nt2-7) ; offset-6mer (nt3-8, nt2 mismatch)
and placed by signed distance of its nearest edge from the core (0 = overlaps core; - = 5', + = 3').
Per type x bin (50 nt):  p_pos / p_neg = share of positives / negatives with >= 1 such site,
  r = p_pos / p_neg (cognate), r_ctrl (control miRNA), r_spec = r / r_ctrl (miRNA-specific part),
  excess_frac = (r - 1) / r  (share of the positives' sites above the negative baseline).
95% CIs: bootstrap over rows (100).

    python3 src/flank_seeds/site_type_distance.py   -> results/flank_seeds/site_type_distance.tsv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CNN_SRC, GENOME, MIRBENCH, RES, rc  # noqa: E402

sys.path.insert(0, CNN_SRC)
import build_mre150 as B  # noqa: E402

B.FA = GENOME
F, BIN = 500, 50
TYPES = ["8mer", "7mer-m8", "7mer-A1", "6mer", "offset6"]


def load():
    out = []
    for name, n in [("manakov_test", None), ("manakov_train", 400000)]:
        d = pd.read_csv(f"{MIRBENCH}/{B.DEFAULT_SETS[name][1]}", sep="\t", low_memory=False)
        if n:
            d = d.sample(n, random_state=0)
        d = d.reset_index(drop=True)
        seq, _, ok = B.extend(d, F, F)
        print(name, len(d), "matched", ok, flush=True)
        out.append(pd.DataFrame({"set": name, "label": d.label.astype(int).values, "seq": seq,
                                 "mir": d.noncodingRNA.astype(str).str.upper().str.replace("U", "T").values,
                                 "fam": d.noncodingRNA_fam.astype(str).values}))
    return pd.concat(out, ignore_index=True)


def sites(t, m, L):
    """[(type, signed distance)] for miRNA m in target t; core = t[F:F+L]"""
    res = []
    s6, m8c, n2c = rc(m[1:7]), rc(m[7]), rc(m[1])

    def dist(a, b):                       # site spans t[a:b]
        if b <= F:
            return b - F - 1              # -1 = adjacent 5'
        if a >= F + L:
            return a - (F + L) + 1
        return 0
    j = t.find(s6)
    while j != -1:
        m8 = j > 0 and t[j - 1] == m8c
        a1 = j + 6 < len(t) and t[j + 6] == "A"
        ty = "8mer" if m8 and a1 else "7mer-m8" if m8 else "7mer-A1" if a1 else "6mer"
        res.append((ty, dist(j - m8, j + 6 + a1)))
        j = t.find(s6, j + 1)
    so = rc(m[2:8])
    k = t.find(so)
    while k != -1:
        if not (k + 6 < len(t) and t[k + 6] == n2c):      # else it is a 7mer-m8, counted above
            res.append(("offset6", dist(k, k + 6)))
        k = t.find(so, k + 1)
    return res


def binid(d):
    if d == 0:
        return 0
    b = (abs(d) - 1) // BIN + 1
    return int(np.sign(d) * b)


def main():
    x = load()
    rng = np.random.default_rng(1)
    # control miRNA: different family, same GC count in nt2-8
    mirs = x.drop_duplicates("mir")[["mir", "fam"]].copy()
    mirs["gc"] = mirs.mir.str[1:8].str.count("[GC]")
    pool = {g: d for g, d in mirs.groupby("gc")}
    gc = x.mir.str[1:8].str.count("[GC]").values
    ctrl = np.empty(len(x), dtype=object)
    for g in np.unique(gc):
        idx = np.where(gc == g)[0]
        p = pool[g]
        pick = rng.integers(0, len(p), (len(idx), 4))
        for i, row in zip(idx, pick):
            for r in row:                                      # first draw from another family
                if p.fam.iat[r] != x.fam.iat[i]:
                    ctrl[i] = p.mir.iat[r]; break
            else:
                ctrl[i] = None
    x["ctrl"] = ctrl
    x = x[x.ctrl.notna()].reset_index(drop=True)
    print("rows", len(x), "pos share", x.label.mean().round(3), flush=True)

    nb = F // BIN
    bins = list(range(-nb, nb + 1))
    col = {b: i for i, b in enumerate(bins)}
    H = {k: np.zeros((len(x), len(TYPES), len(bins)), dtype=bool) for k in ["cog", "ctl"]}
    ti = {t: i for i, t in enumerate(TYPES)}
    for i, (t, m, c) in enumerate(zip(x.seq.values, x.mir.values, x.ctrl.values)):
        L = len(t) - 2 * F
        for k, mm in [("cog", m), ("ctl", c)]:
            for ty, d in sites(t, mm, L):
                H[k][i, ti[ty], col[binid(d)]] = True
        if i % 200000 == 0:
            print(i, flush=True)

    y = x.label.values == 1
    rows = []
    B_ = 100
    bs = [rng.integers(0, len(x), len(x)) for _ in range(B_)]

    def stat(h, yy):
        p1, p0 = h[yy].mean(0), h[~yy].mean(0)
        return p1, p0, p1 / np.where(p0 > 0, p0, np.nan)
    p1, p0, r = stat(H["cog"], y)
    q1, q0, rc_ = stat(H["ctl"], y)
    # bootstrap CIs (per row resampling) for r and r_spec
    br, bs_ = [], []
    for ix in bs:
        _, _, a = stat(H["cog"][ix], y[ix]); _, _, b = stat(H["ctl"][ix], y[ix])
        br.append(a); bs_.append(a / b)
    br, bs_ = np.array(br), np.array(bs_)
    with np.errstate(invalid="ignore"):
        rlo, rhi = np.nanpercentile(br, [2.5, 97.5], axis=0)
        slo, shi = np.nanpercentile(bs_, [2.5, 97.5], axis=0)
    for a, ty in enumerate(TYPES):
        for b, bn in enumerate(bins):
            lo = 0 if bn == 0 else (abs(bn) - 1) * BIN + 1
            hi = 0 if bn == 0 else abs(bn) * BIN
            rows.append({"type": ty, "side": "core" if bn == 0 else ("down" if bn > 0 else "up"),
                         "bin": "core" if bn == 0 else f"{lo}-{hi}",
                         "n_pos_with": int(H["cog"][y, a, b].sum()), "n_neg_with": int(H["cog"][~y, a, b].sum()),
                         "p_pos": p1[a, b], "p_neg": p0[a, b], "r": r[a, b], "r_lo": rlo[a, b], "r_hi": rhi[a, b],
                         "r_ctrl": rc_[a, b], "r_spec": r[a, b] / rc_[a, b], "spec_lo": slo[a, b], "spec_hi": shi[a, b],
                         "excess_frac": (r[a, b] - 1) / r[a, b]})
    t = pd.DataFrame(rows)
    os.makedirs(RES, exist_ok=True)
    t.to_csv(f"{RES}/site_type_distance.tsv", sep="\t", index=False, float_format="%.4g")
    with pd.option_context("display.width", 250, "display.max_rows", 300):
        for ty in TYPES:
            s = t[t.type == ty]
            w = s[s.side != "up"].set_index("bin")[["n_pos_with", "r", "r_ctrl", "r_spec"]]
            u = s[s.side != "down"].set_index("bin")[["n_pos_with", "r", "r_ctrl", "r_spec"]]
            print(f"\n## {ty}   (downstream | upstream)")
            print(w.join(u, rsuffix="_up").round(3).to_string())


if __name__ == "__main__":
    main()
