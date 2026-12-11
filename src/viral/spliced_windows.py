#!/usr/bin/env python3
"""Parallel site sets whose windows are cut from **spliced** transcript sequence.

`build_windows.py` cuts 50 nt from genomic hg38 around the MRE midpoint. A site within
25 nt of an exon boundary therefore gets a window carrying intronic bases that are not in
the mature mRNA -- sequence AGO never sees. Measured against each site's own
``transcript_id``, 19-27% of windows across the four coordinate-sound sets are impure, and
MRESeeker reads markedly lower on them (`results/viral/README.md`, Limitations).

This script builds the counterfactual rather than replacing the primary sets: it rewrites
**only** the ``gene`` column of an existing positives table, taking the same 50 nt from the
spliced transcript instead of the genome. miRNA, family, label and every meta column are
carried through untouched, so the spliced set is row-matched to a subset of the genomic
set and the comparison isolates the window sequence and nothing else.

    python3 src/viral/spliced_windows.py --prefix kshv_hyb_min2

Rows that cannot be placed in spliced space are **dropped, not padded or back-filled**:
an intronic midpoint has no transcript position, and a window running off a transcript end
would have to invent sequence. ``src_row`` records each kept row's index in the genomic
table, which is what lets the paired comparison restrict the genomic set to the same rows
instead of comparing against a different row population.

Verification: on a window that is already fully exonic the spliced cut **must** reproduce
the genomic cut byte for byte. The script asserts this on every such row and aborts if any
disagrees -- that is the check that catches a strand or offset error, since those two paths
share no code.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from build_windows import cut                 # noqa: E402
from genome import Fasta                      # noqa: E402
from transcripts import Transcripts           # noqa: E402

ROOT = HERE.parent.parent
D = ROOT / "data" / "viral"
WIN = 50


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", required=True,
                    help="set prefix, e.g. kshv_hyb_min2 (reads <prefix>_positives.tsv)")
    ap.add_argument("--win", type=int, default=WIN)
    a = ap.parse_args()

    pos = pd.read_csv(D / f"{a.prefix}_positives.tsv", sep="\t")
    meta = pd.read_csv(D / f"{a.prefix}_meta.tsv", sep="\t")
    if len(pos) != len(meta):
        sys.exit(f"{a.prefix}: positives {len(pos)} != meta {len(meta)}; the two must be "
                 f"row-aligned for src_row to mean anything")

    T, fa = Transcripts(), Fasta()
    keep, seqs, why = [], [], {"retired": 0, "intronic_or_edge": 0}
    checked = identical = 0

    for i, r in enumerate(meta.itertuples(index=False)):
        t = T.get(str(r.transcript_id))
        if t is None:
            why["retired"] += 1
            continue
        lo, hi = int(r.mre_start) - 1, int(r.mre_end)
        mid = (lo + hi) // 2
        sp = t.spliced(fa, a.win, mid)
        if sp is None:
            why["intronic_or_edge"] += 1
            continue
        # Cross-check: a window already free of intronic bases must come out identical.
        ex = sorted((min(x, y), max(x, y)) for x, y in t.exons)
        cov = sum(max(0, min(mid + a.win // 2, e) - max(mid - a.win // 2, s))
                  for s, e in ex)
        if cov == a.win:
            checked += 1
            g = cut(fa, r.chromosome, lo, hi, str(r.strand) in ("Minus", "-"), a.win)
            if g == sp:
                identical += 1
            else:
                sys.exit(f"ERROR: row {i} ({r.transcript_id}, strand {r.strand}) has a "
                         f"fully exonic window, so the spliced and genomic cuts must "
                         f"agree, but\n  genomic {g}\n  spliced {sp}\nThe strand "
                         f"convention or the centre offset is wrong.")
        keep.append(i)
        seqs.append(sp)

    n0 = len(pos)
    print(f"{a.prefix}: {len(keep):,}/{n0:,} rows placed in spliced space "
          f"({len(keep)/n0:.1%})")
    print(f"  dropped: {why['retired']:,} transcript retired, "
          f"{why['intronic_or_edge']:,} intronic midpoint or window off transcript end")
    print(f"  GATE spliced==genomic on fully-exonic windows: {identical:,}/{checked:,}")
    if checked and identical != checked:
        sys.exit("ERROR: gate failed")

    out = pos.iloc[keep].copy().reset_index(drop=True)
    out["gene"] = seqs
    bad = out.gene.str.len() != a.win
    if bad.any():
        sys.exit(f"ERROR: {int(bad.sum())} windows are not {a.win} nt")
    mo = meta.iloc[keep].copy().reset_index(drop=True)
    mo["src_row"] = keep

    po = D / f"{a.prefix}_spliced_positives.tsv"
    mp = D / f"{a.prefix}_spliced_meta.tsv"
    out.to_csv(po, sep="\t", index=False)
    mo.to_csv(mp, sep="\t", index=False)
    n_diff = sum(1 for i, s in zip(keep, seqs)
                 if s != pos.gene.iloc[i])
    print(f"  windows differing from the genomic cut: {n_diff:,} "
          f"({n_diff/len(keep):.1%} of kept)")
    print(f"wrote {len(out):,} positives -> {po}\n      {len(mo):,} meta      -> {mp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
