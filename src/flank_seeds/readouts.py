#!/usr/bin/env python3
"""Do sites with a seed in the +-50 nt flank bind? Two readouts that use no CNN and no miRBench label.

Rows are grouped by the innermost window (50 / 150 / 300 nt) that holds a canonical site (8mer ... offset-6mer) of the
row's own miRNA: core, flank150 (none in the 50 nt, one within +-50 nt), flank300, noseed300.

  occupancy  Manakov Expt8 (HEK293T over-expressing miR-1 or miR-124): AGO2 IP/input change at chimera sites, own-oe
             minus other-oe; site defined in one replicate, measured in the other; input-gated.
             median_gain is the plain median. resp subtracts the median of endogenous-miRNA sites in the same stratum
             and defining library (the plain gain holds a library offset); resp_lo/hi = bootstrap 95% CI.
             frac_core = resp / resp of the core stratum.
  mixing     human/rat mixed lysates: share of human-only / rat-only miRNA chimeras whose target is from the same
             species. Cross-species chimeras can only form after lysis. lo/hi = binomial (Wilson) 95% CI.

    python3 src/flank_seeds/readouts.py   -> results/flank_seeds/{occupancy,mixing}.tsv
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CNN_SRC, GENOME, HYB, NPROC, RES, WINDOWS, norm, seed_stratum  # noqa: E402

sys.path.insert(0, CNN_SRC)
import build_mre150 as B  # noqa: E402

B.FA = GENOME
STRATA = ["core", "flank150", "flank300", "noseed300"]
VO = f"{HYB}/data/validate_overexpression"


def strata(g50, g150, g300, mir):
    with Pool(NPROC) as pool:
        return np.array(pool.starmap(seed_stratum, zip(g50, g150, g300, mir), chunksize=2048))


def windows(name):
    d = {w: pd.read_csv(f"{WINDOWS}/{w}/{name}.tsv", sep="\t", low_memory=False) for w in ["50", "150", "300"]}
    x = d["50"]
    x["stratum"] = strata(*[norm(d[w].gene) for w in ["50", "150", "300"]], norm(x.noncodingRNA))
    return x


def expt8_sites():
    """miR-1 / miR-124 and endogenous-miRNA sites with their windows (only these carry the endogenous null)"""
    s = pd.read_csv(f"{VO}/sites.tsv", sep="\t").drop_duplicates(["site_id", "which", "rep"])
    s = s.rename(columns={"rep": "defined_in"})[["site_id", "which", "defined_in", "site_class", "cond", "chr", "start",
                                                 "end", "strand", "gene", "mirna_seq"]]
    x = pd.read_csv(f"{VO}/occupancy.tsv", sep="\t")
    x = x.merge(s, on=["site_id", "which", "defined_in", "site_class"], how="inner").reset_index(drop=True)
    x["gene"], m = norm(x.gene), norm(x.mirna_seq)
    g150, n, k = B.extend(x, 50, 50)
    g300, _, k3 = B.extend(x, 125, 125)
    print(f"Expt8 rows {len(x):,}; genome-matched 150 {k:,} / 300 {k3:,} of {n:,}", flush=True)
    x["stratum"] = strata(x.gene, g150, g300, m)
    return x[x.input_gate.astype(str) == "True"]


def response(v, sg, cnd, ev, ec):
    """median over sites of sign * (delta - median delta of endogenous sites with the same defining condition)"""
    out = []
    for s in (1.0, -1.0):
        for c in np.unique(cnd[sg == s]):
            em = ec == c
            out.append(s * (v[(sg == s) & (cnd == c)] - np.median(ev[em] if em.sum() >= 20 else ev)))
    return np.median(np.concatenate(out))


def occupancy():
    w = windows("occupancy")
    w = w[w.input_gate.astype(str) == "True"]
    x = expt8_sites()
    rows = []
    for st in STRATA:
        a, d = w[w.stratum == st], x[x.stratum == st]
        # miR-1 sites first: the bootstrap resamples by position
        o = pd.concat([d[d.which == "miR1"], d[d.which == "miR124"]])
        e = d[d.which == "endogenous"]
        v, c = o.delta_miR1_minus_miR124.to_numpy(), o.cond.to_numpy()
        sg = np.where(o.which == "miR1", 1.0, -1.0)
        ev, ec = e.delta_miR1_minus_miR124.to_numpy(), e.cond.to_numpy()
        rng, bs = np.random.default_rng(1), []
        for _ in range(400):
            i, j = rng.integers(0, len(v), len(v)), rng.integers(0, len(ev), len(ev))
            bs.append(response(v[i], sg[i], c[i], ev[j], ec[j]))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append(dict(stratum=st, n_windows=len(a), median_gain=a.gain.median(), n_miR1=int((sg > 0).sum()),
                         n_miR124=int((sg < 0).sum()), n_endo=len(e), resp=response(v, sg, c, ev, ec), resp_lo=lo, resp_hi=hi))
    t = pd.DataFrame(rows)
    t["frac_core"] = t.resp / t.resp[0]
    return t


def mixing():
    x = windows("mixing")
    rows = []
    for st in STRATA:
        for sp, d in [("both", x)] + list(x.groupby("mirna_species")):
            r = d.real[d.stratum == st]
            ci = binomtest(int(r.sum()), len(r)).proportion_ci(method="wilson")
            rows.append(dict(stratum=st, mirna_species=sp, n=len(r), share_same_species=r.mean(), lo=ci.low, hi=ci.high))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True)
    for name, f in [("occupancy", occupancy), ("mixing", mixing)]:
        t = f()
        t.to_csv(f"{RES}/{name}.tsv", sep="\t", index=False, float_format="%.4f")
        print(f"\n## {name}\n{t.round(3).to_string(index=False)}", flush=True)
