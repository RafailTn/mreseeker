#!/usr/bin/env python3
"""Do our re-called chimeras reproduce the authors' published pair list?

This is the correctness gate the KSHV arm never had. Ungerleider et al. published
pair-level hybrid tables (ppat.1009217.s015.xlsx, one sheet per cell line) built from the
same reads we just reprocessed. If our pipeline is calling the same events, their
best-supported pairs should turn up in ours; if it is calling noise, they will not.

Asymmetry is expected and is not a failure by itself:
 * we ran ONE replicate of three, so their pooled list is deeper than ours;
 * they report every hybrid, we keep only mRNA targets that re-anchor in GENCODE v47;
 * their mRNA column is a gene symbol, so the comparison is at gene level.
The number to read is recall of THEIR high-support pairs, as a function of their support.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

SRC = Path("/mnt/raid1/rafail/mreseeker_cnn/src/viral")
sys.path.insert(0, str(SRC))
from microt_sites import sheet_rows            # noqa: E402

XLSX = Path("/mnt/raid1/rafail/mreseeker_cnn/data/viral/hyb/ebv/ppat.1009217.s015.xlsx")


def theirs(sheet: str) -> dict[tuple[str, str], float]:
    rows = list(sheet_rows(str(XLSX), sheet))
    hdr = [str(c).strip() for c in rows[0]]
    i_mir, i_gene = hdr.index("microRNA"), hdr.index("mRNA")
    i_cpm = hdr.index("Hybrid Counts per Million")
    out: dict[tuple[str, str], float] = {}
    for r in rows[1:]:
        if len(r) <= i_cpm or not str(r[i_mir]).strip():
            continue
        try:
            cpm = float(r[i_cpm])
        except (TypeError, ValueError):
            continue
        key = (str(r[i_mir]).strip(), str(r[i_gene]).strip().upper())
        out[key] = max(out.get(key, 0.0), cpm)
    return out


def ours(path: Path) -> dict[tuple[str, str], int]:
    out: dict[tuple[str, str], int] = defaultdict(int)
    with path.open() as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        i_mir, i_gene = hdr.index("mirna_name"), hdr.index("gene_name")
        i_reads = hdr.index("n_reads") if "n_reads" in hdr else None
        for line in fh:
            f = line.rstrip("\n").split("\t")
            n = int(float(f[i_reads])) if i_reads is not None else 1
            out[(f[i_mir].strip(), f[i_gene].strip().upper())] += n
    return out


def report(sheet: str, site_tsv: Path) -> None:
    T, O = theirs(sheet), ours(site_tsv)
    # Their miRNA naming is miRBase-current (ebv-miR-BART7-3p); ours is resolved by
    # sequence against miRBase v22.1, so the two vocabularies already agree. Compare both
    # at pair level and, separately, ignoring the miRNA, to separate "wrong gene" from
    # "wrong miRNA assignment".
    tp = set(T) & set(O)
    tg = {g for _, g in T}
    og = {g for _, g in O}
    print(f"\n=== {sheet}  vs  {site_tsv.name}")
    print(f"  their pairs: {len(T):,}   ours: {len(O):,}   shared: {len(tp):,}")
    print(f"  their genes: {len(tg):,}   ours: {len(og):,}   shared: {len(tg & og):,}")
    if T:
        print(f"  recall of their pairs: {len(tp) / len(T):.3f}"
              f"   precision vs their list: {len(tp) / max(len(O), 1):.3f}")
    # Recall by their support decile: the real signal.
    ranked = sorted(T.items(), key=lambda kv: -kv[1])
    print("  recall of their pairs by their hybrid-CPM rank:")
    for lo, hi in [(0, 100), (100, 500), (500, 1000), (1000, 5000), (5000, len(ranked))]:
        chunk = ranked[lo:hi]
        if not chunk:
            continue
        hit = sum(1 for k, _ in chunk if k in O)
        print(f"    top {lo:>5}-{min(hi, len(ranked)):<5} n={len(chunk):>5}  "
              f"recall={hit / len(chunk):.3f}")
    # Their miRNAs we never see at all: a naming or reference problem if large.
    tm = {m for m, _ in T}
    om = {m for m, _ in O}
    miss = sorted(tm - om)
    print(f"  their miRNAs: {len(tm)}   ours: {len(om)}   theirs-not-ours: {len(miss)}")
    if miss[:10]:
        print(f"    e.g. {miss[:10]}")


if __name__ == "__main__":
    report(sys.argv[1], Path(sys.argv[2]))
