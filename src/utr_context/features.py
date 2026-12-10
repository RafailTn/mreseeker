"""3'UTR context features for every placed row, for the row's miRNA and for a matched control miRNA.

    python3 src/utr_context/features.py

Only sites *outside* the 50-nt window count (the window is what the CNN already sees). Distance d = nt between
the site and the nearest window edge (1 = adjacent). Rings: A = 1-50 nt (what a 150-nt window adds),
B = 51-500, C = >500 (rest of the UTR).

miRNA-specific (prefix m_ for the row's miRNA, c_ for the control):
  {A,B,C}_n8, {A,B,C}_n7 (7mer-m8 + 7mer-A1), {A,B,C}_n6 (6mer only)
  near40   7mer+ sites 1-40 nt from the window (cooperative spacing)
  logmin7  log1p distance to the nearest 7mer+ site (log1p(5000) when none)
  logmin7_BC  the same, counting only sites >50 nt from the window (rings B, C)
miRNA-independent (identical for a positive and its twin negative):
  log_len, rel_pos, log_d_stop, log_d_end, au_flank (30 nt each side of the window), au_utr

Control miRNA: one per real miRNA, fixed: another family (another seed for the occupancy miRNAs), same G+C count
in seed nt 2-8, drawn from the fit set's miRNAs. If the m_ gain is a UTR-composition prior rather than
miRNA-specific pairing, c_ features give the same gain.

Writes data/utr_context/feat/<set>.tsv.gz (row-aligned; NaN = not in a 3'UTR).
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DATA, FIT_SET, NPROC, OCC, STRATA, TEST_SETS, TRAIN_SET, WIN,  # noqa: E402
                    dna, sites)

RINGS = [("A", 1, 50), ("B", 51, 500), ("C", 501, 10 ** 9)]
KIND = {"8mer": "n8", "7mer-m8": "n7", "7mer-A1": "n7", "6mer": "n6"}
MFEAT = [f"{r}_{k}" for r, _, _ in RINGS for k in ("n8", "n7", "n6")] + ["near40", "logmin7", "logmin7_BC"]
UFEAT = ["log_len", "rel_pos", "log_d_stop", "log_d_end", "au_flank", "au_utr"]
SEQ = {}


def au(s):
    return (s.count("A") + s.count("T")) / len(s) if s else np.nan


def mir_feats(t, m, w0s):
    """features of miRNA m on UTR t for windows starting at each w0 in w0s"""
    S = sites(t, m)
    lo = np.array([s[0] for s in S], int); hi = np.array([s[1] for s in S], int)
    kind = np.array([KIND[s[2]] for s in S])
    out = np.zeros((len(w0s), len(MFEAT)))
    for i, w0 in enumerate(w0s):
        w1 = w0 + WIN
        d = np.where(hi <= w0, w0 - hi + 1, np.where(lo >= w1, lo - w1 + 1, 0))
        o = d > 0
        f = []
        for _, a, b in RINGS:
            r = o & (d >= a) & (d <= b)
            f += [np.sum(r & (kind == "n8")), np.sum(r & (kind == "n7")), np.sum(r & (kind == "n6"))]
        strong = o & (kind != "n6")
        f.append(np.sum(strong & (d <= 40)))
        f.append(np.log1p(d[strong].min()) if strong.any() else np.log1p(5000))
        far = strong & (d > 50)
        f.append(np.log1p(d[far].min()) if far.any() else np.log1p(5000))
        out[i] = f
    return out


def work(task):
    tid, m, mc, idx, w0s = task
    t = SEQ[tid]
    a = mir_feats(t, m, w0s)
    c = mir_feats(t, mc, w0s) if mc else np.full_like(a, np.nan)
    L = len(t)
    u = np.array([[np.log(L), (w0 + WIN / 2) / L, np.log1p(max(w0, 0)), np.log1p(max(L - w0 - WIN, 0)),
                   au(t[max(0, w0 - 30):max(0, w0)] + t[w0 + WIN:w0 + WIN + 30]), au(t)] for w0 in w0s])
    return idx, a, c, u


def seed_gc(m):
    return sum(ch in "GC" for ch in m[1:8])


def controls(pool, fam_of, rng):
    """real miRNA -> control miRNA (other family, other 2-7 seed, same seed GC)"""
    pool = sorted(set(pool))
    by_gc = {}
    for m in pool:
        by_gc.setdefault(seed_gc(m), []).append(m)
    def pick(m):
        c = [x for x in by_gc.get(seed_gc(m), []) if x[1:7] != m[1:7]
             and (fam_of.get(x) is None or fam_of.get(x) != fam_of.get(m))]
        return c[rng.integers(len(c))] if c else ""
    return pick


def main():
    utr = pd.read_csv(f"{DATA}/utr3.tsv.gz", sep="\t", usecols=["tid", "seq"])
    SEQ.update(zip(utr.tid, utr.seq))
    os.makedirs(f"{DATA}/feat", exist_ok=True)
    fit = pd.read_csv(f"{STRATA}/{FIT_SET}.tsv.gz", sep="\t", usecols=["noncodingRNA", "noncodingRNA_fam"])
    fit["m"] = fit.noncodingRNA.map(dna)
    fam_of = dict(zip(fit.m, fit.noncodingRNA_fam))
    pick = controls(fit.m.unique(), fam_of, np.random.default_rng(0))

    for s in [TRAIN_SET, FIT_SET] + TEST_SETS + ["occupancy"]:
        if s == "occupancy":
            d = pd.read_csv(OCC, sep="\t", usecols=["noncodingRNA"])
        else:
            d = pd.read_csv(f"{STRATA}/{s}.tsv.gz", sep="\t", usecols=["noncodingRNA", "noncodingRNA_fam"],
                            low_memory=False)
            fam_of.update(zip(d.noncodingRNA.map(dna), d.noncodingRNA_fam))
        mp = pd.read_csv(f"{DATA}/map/{s}.tsv.gz", sep="\t", keep_default_na=False)
        d["m"] = d.noncodingRNA.map(dna).to_numpy()
        d["tid"] = mp.tid.to_numpy(); d["w0"] = mp.w0.to_numpy()
        ctl = {m: pick(m) for m in d.m.unique()}
        sub = d[d.tid != ""]
        tasks = [(tid, m, ctl[m], g.index.to_numpy(), g.w0.to_numpy()) for (tid, m), g in sub.groupby(["tid", "m"])]
        A = np.full((len(d), len(MFEAT)), np.nan); C = A.copy(); U = np.full((len(d), len(UFEAT)), np.nan)
        with Pool(NPROC) as p:
            for idx, a, c, u in p.imap_unordered(work, tasks, chunksize=200):
                A[idx], C[idx], U[idx] = a, c, u
        out = pd.concat([pd.DataFrame(A, columns=[f"m_{x}" for x in MFEAT]),
                         pd.DataFrame(C, columns=[f"c_{x}" for x in MFEAT]),
                         pd.DataFrame(U, columns=UFEAT)], axis=1)
        out.insert(0, "in_utr", (d.tid != "").to_numpy())
        out.insert(1, "ctl_mirna", d.m.map(ctl).to_numpy())
        out.to_csv(f"{DATA}/feat/{s}.tsv.gz", sep="\t", index=False, float_format="%.5g")
        print(f"{s}: {len(d)} rows, {len(sub)} placed, {len(tasks)} (UTR, miRNA) pairs; "
              f"no control for {np.mean([ctl[m] == '' for m in d.m.unique()]):.1%} of miRNAs", flush=True)


if __name__ == "__main__":
    main()
