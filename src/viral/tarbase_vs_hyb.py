#!/usr/bin/env python3
"""Does TarBase v9 put the viral MRE where the chimeric reads actually are?

This script exists because the hybrid arm scored far better than the TarBase arm --
MRESeeker twin AUC 0.81 against 0.53 -- on what is supposed to be *the same experiment*,
and a difference that size demands a mechanism rather than the word "curation".

The comparison is as tightly controlled as it gets. Every TarBase KSHV chimeric row comes
from one publication, PMID 29386283 (Gay et al. 2018), cell line TIVE-LTC -- which is
GEO GSE101978, the nine libraries ``hyb_sites.py`` parses. Same reads, same cells, two
renderings of them.

What it finds, and the three questions it separates:

1. **Do they agree on the interactions?**  Yes. 86.3% of TarBase's (miRNA, gene) pairs
   are also in the hybrid tables, and 92.9% of its genes.
2. **Do they agree on the site?**  No. Restricting to pairs *both* sources list, only
   6.8% of TarBase MREs fall within 50 nt of any chimeric footprint of that miRNA in that
   gene. Read that rate against the within-gene null computed by ``null_placement.py``:
   it is only 5.3x chance, where TarBase's PAR-CLIP viral imports reach 61x. (The raw
   median distance, 16.9 kb, is reported below as a descriptive statistic only -- a null
   position in these genes sits a few kb from a footprint too, so the median alone is not
   evidence.)
3. **Do they agree on the region?**  No. On those same pairs TarBase reads 1309 CDS : 22
   3'UTR (59:1); the reads underneath read 6319 : 2307 (2.7:1).

So TarBase identifies the right gene and then places the binding site somewhere else
inside it -- usually tens of kilobases away, and almost always labelled CDS. The
coordinates are genuine genomic positions (``gates.gene_containment`` passes 8412/8412),
they are simply not the positions of the reads.

Why believe the hybrid placement over TarBase's, rather than the reverse? Three
independent lines, none of which involves a model score:

* the hybrid site is anchored to **the read's own target half**, matched base-for-base
  against the transcript -- the most direct evidence available;
* its canonical seed-site rate is 0.148 against TarBase's 0.028, which is the
  shuffled-miRNA background;
* its enrichment over shuffled miRNAs is 9.5x against TarBase's ~2x.

A window centred on a position 17 kb from the real site has no reason to contain a seed
match, and that is exactly what TarBase's rate shows.

    python3 src/viral/tarbase_vs_hyb.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent.parent
THRESHOLDS = (0, 5, 10, 25, 50, 100, 1000, 10_000)


def nearest(mids: np.ndarray, x: int) -> int:
    """Distance from *x* to the nearest value in the sorted array *mids*."""
    j = int(np.searchsorted(mids, x))
    cand = [mids[k] for k in (j - 1, j) if 0 <= k < len(mids)]
    return min(abs(int(c) - x) for c in cand)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tarbase", default=f"{ROOT}/data/viral/tarbase_viral_sites.tsv")
    ap.add_argument("--hyb", default=f"{ROOT}/data/viral/kshv_hyb_sites.tsv")
    ap.add_argument("--prefix", default="kshv-",
                    help="Only this organism's miRNAs: the hybrid libraries are KSHV.")
    a = ap.parse_args()

    for p in (a.tarbase, a.hyb):
        if not Path(p).exists():
            sys.exit(f"ERROR: {p} not found -- see the run order in results/viral/README.md")

    tb = pd.read_csv(a.tarbase, sep="\t", keep_default_na=False, na_values=[""])
    hy = pd.read_csv(a.hyb, sep="\t")
    tb = tb[(tb.is_chimeric == 1)
            & tb.mirna_name.astype(str).str.startswith(a.prefix)
            & tb.species.eq("Homo sapiens")].dropna(subset=["mre_start", "mre_end"])
    tb["gene_name"] = tb.gene_name.astype(str)
    hy["gene_name"] = hy.gene_name.astype(str)

    # Provenance first: the whole comparison is only fair if it is one experiment.
    src = tb.groupby(["pubmed_id", "first_author", "year", "cell_line"]).size()
    print("publications behind TarBase's chimeric rows for this organism:")
    print(src.to_string(), "\n")
    if len(src) > 1:
        print("NOTE: more than one study -- the hybrid tables cover only GSE101978, so "
              "rows from other publications cannot be expected to match.\n")

    tb["mid"] = (tb.mre_start.astype(int) + tb.mre_end.astype(int)) // 2
    hy["mid"] = (hy.mre_start + hy.mre_end) // 2

    # ---- 1. the interactions -------------------------------------------------
    key = ["mirna_id", "gene_name"]
    tbp = set(map(tuple, tb[key].values))
    hyp = set(map(tuple, hy[key].values))
    tbg, hyg = {g for _, g in tbp}, {g for _, g in hyp}
    print(f"TarBase chimeric : {len(tbp):>6} (miRNA, gene) pairs over {len(tbg):>5} genes, "
          f"{tb.mirna_id.nunique()} miRNAs")
    print(f"hybrid tables    : {len(hyp):>6} (miRNA, gene) pairs over {len(hyg):>5} genes, "
          f"{hy.mirna_id.nunique()} miRNAs")
    print(f"  pairs in both  : {len(tbp & hyp):>6} = {len(tbp & hyp) / len(tbp):.3f} "
          f"of TarBase's")
    print(f"  genes in both  : {len(tbg & hyg):>6} = {len(tbg & hyg) / len(tbg):.3f} "
          f"of TarBase's")

    # ---- 2. the site ---------------------------------------------------------
    idx = {k: np.sort(g.mid.values) for k, g in hy.groupby(key)}
    reg = {k: set(g.gene_location) for k, g in hy.groupby(key)}
    d, rtb, agree = [], [], 0
    for acc, gene, mid, rg in zip(tb.mirna_id, tb.gene_name, tb.mid, tb.gene_location):
        mids = idx.get((acc, gene))
        if mids is None:
            continue                      # pair absent from the hybrids: question 1, not 2
        d.append(nearest(mids, mid))
        rtb.append(rg)
        agree += rg in reg[(acc, gene)]
    if not d:
        sys.exit("no shared (miRNA, gene) pairs -- nothing to compare")
    d = np.array(d)
    print(f"\nOn the {len(d)} TarBase MREs whose pair the hybrids also list, distance to "
          f"the nearest\nchimeric footprint of the SAME miRNA in the SAME gene:")
    for t in THRESHOLDS:
        print(f"   <= {t:>6} nt: {np.mean(d <= t):.3f}")
    print(f"   median {np.median(d):,.0f} nt, 90th pct {np.percentile(d, 90):,.0f} nt")

    # ---- 3. the region -------------------------------------------------------
    flat = [x for k in reg for x in reg[k]]
    print(f"\nTarBase's region label matches some footprint of the same pair: "
          f"{agree}/{len(rtb)} = {agree / len(rtb):.3f}")
    print(f"  TarBase region mix on these rows : "
          f"{pd.Series(rtb).value_counts().to_dict()}")
    print(f"  hybrid  region mix on these pairs: "
          f"{pd.Series(flat).value_counts().to_dict()}")

    near = float(np.mean(d <= 50))
    print(f"\nVERDICT: the two sources agree on {len(tbp & hyp) / len(tbp):.0%} of the "
          f"interactions and on {near:.0%} of the\nsite positions. A window centred "
          f"{np.median(d):,.0f} nt from the read is not a binding site, which is why "
          f"the\nTarBase arm's canonical-site rate sits at the shuffled-miRNA background "
          f"and its twin AUC\nsits at chance. Treat TarBase v9 viral MRE *coordinates* "
          f"as unreliable; its *interactions*\nare fine.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
