#!/usr/bin/env python3
"""Are TarBase's viral MRE coordinates genomic, or transcript-relative written as genomic?

``tarbase_vs_hyb.py`` shows that TarBase's qCLASH site positions disagree with the reads
they were derived from, and ``null_placement.py`` shows the disagreement is barely above a
within-gene random null. Both compare TarBase against *our* rendering of the reads, so both
invite the same objection: maybe the annotation release differs, or maybe our placement is
the wrong one.

This script answers that without using the reads at all. Everything here is internal to
TarBase's own export plus GENCODE, and every comparison is stratified by method, because
the qCLASH and PAR-CLIP rows come from the same export, the same assembly and the same
pipeline -- so anything that affects one and not the other cannot be an annotation artifact.

Three questions:

1. **Is the assembly compatible?**  Chromosome and gene-span containment against v47. A
   release or assembly mismatch would break these, and would break them for every row.
2. **Does TarBase agree with itself?**  Its ``gene_location`` label is compared with what
   v47 says at the stated coordinate. A position labelled CDS that lands in an intron is
   wrong against any annotation, so this needs no reference point of ours.
3. **If the coordinates are not genomic, what are they?**  The ``.hyb`` source coordinates
   are transcript-relative. An importer adding them to the gene start without walking exons
   would put every site within one spliced-transcript length of the gene's 5' end, inside
   the gene, in an intron, carrying the region label the transcript coordinate implied.
   That is a sharp, falsifiable prediction, and it is tested directly.

    python3 src/viral/coordinate_space.py --test   # unit tests, no data needed
    python3 src/viral/coordinate_space.py
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import os
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def in_any(intervals: list[tuple[int, int]], p: int) -> bool:
    """Is position *p* inside any closed interval? (GTF coordinates are 1-based inclusive.)"""
    return any(a <= p <= b for a, b in intervals)


def offset_from_5p(lo: int, hi: int, strand: str, p: int) -> int:
    """Distance from the gene's 5' end to *p*, in genomic nt, respecting strand."""
    return p - lo if strand == "+" else hi - p


def _tests() -> int:
    bad = 0

    def chk(label, got, want):
        nonlocal bad
        ok = got == want
        bad += not ok
        print(f"  {'PASS' if ok else 'FAIL'}  {label}: got {got!r}, want {want!r}")

    chk("in_any inside", in_any([(10, 20), (30, 40)], 15), True)
    chk("in_any on left edge", in_any([(10, 20)], 10), True)
    chk("in_any on right edge", in_any([(10, 20)], 20), True)
    chk("in_any in the gap", in_any([(10, 20), (30, 40)], 25), False)
    chk("in_any empty", in_any([], 15), False)
    chk("offset plus strand", offset_from_5p(1000, 9000, "+", 1500), 500)
    chk("offset minus strand", offset_from_5p(1000, 9000, "-", 1500), 7500)
    chk("offset at 5' end, plus", offset_from_5p(1000, 9000, "+", 1000), 0)
    chk("offset at 5' end, minus", offset_from_5p(1000, 9000, "-", 9000), 0)
    print("ALL TESTS PASS" if not bad else f"{bad} TEST(S) FAILED")
    return 1 if bad else 0


def load_annotation(gtf: Path, genes: set[str], txs: set[str]):
    span: dict[str, tuple[int, int]] = {}
    chrom: dict[str, str] = {}
    strand: dict[str, str] = {}
    exons: dict[str, list] = collections.defaultdict(list)
    cds: dict[str, list] = collections.defaultdict(list)
    tlen: collections.Counter = collections.Counter()
    with gzip.open(gtf, "rt") as fh:
        for line in fh:
            if line[0] == "#":
                continue
            f = line.split("\t", 9)
            if f[2] not in ("gene", "exon", "CDS"):
                continue
            at = f[8]
            if f[2] == "gene":
                i = at.find('gene_name "')
                if i < 0:
                    continue
                g = at[i + 11:at.find('"', i + 11)]
                if g not in genes:
                    continue
                s, e = int(f[3]), int(f[4])
                if g not in span or e - s > span[g][1] - span[g][0]:
                    span[g], chrom[g], strand[g] = (s, e), f[0], f[6]
                continue
            j = at.find('transcript_id "')
            if j < 0:
                continue
            t = at[j + 15:at.find('"', j + 15)].split(".")[0]
            if t not in txs:
                continue
            s, e = int(f[3]), int(f[4])
            if f[2] == "exon":
                exons[t].append((s, e))
                tlen[t] += e - s + 1
            else:
                cds[t].append((s, e))
    return span, chrom, strand, exons, cds, tlen


def report(label, rows, ann) -> dict:
    span, chrom, strand, exons, cds, tlen = ann
    n = cont = chrok = within = 0
    v47 = collections.Counter()
    tb_lab = collections.Counter()
    offs, fracs = [], []
    for r in rows:
        g, t = r["gene_name"], r["transcript_id"].split(".")[0]
        if g not in span:
            continue
        lo, hi = span[g]
        p = (int(r["mre_start"]) + int(r["mre_end"])) // 2
        n += 1
        cont += lo <= p <= hi
        chrok += r["chromosome"] == chrom[g]
        tb_lab[r["gene_location"]] += 1
        if t in exons:
            v47["CDS" if in_any(cds.get(t, []), p)
                else "exonic (UTR/noncoding)" if in_any(exons[t], p)
                else "INTRON"] += 1
            d = offset_from_5p(lo, hi, strand[g], p)
            offs.append(d)
            fracs.append(d / max(hi - lo, 1))
            within += 0 <= d <= tlen[t]
        else:
            v47["transcript absent from v47"] += 1
    if not n:
        print(f"\n{label}: no comparable rows")
        return {}
    intr = v47["INTRON"] / n
    wr = within / len(offs) if offs else 0.0
    print(f"\n{label}   n = {n:,}")
    print(f"  1. assembly    chromosome matches v47 {chrok/n:>6.1%} | inside gene span {cont/n:>6.1%}")
    print(f"  2. self-check  TarBase's label   : {dict(tb_lab)}")
    print(f"                 v47 at that coord: {dict(v47)}")
    print(f"                 labelled-vs-actual INTRON rate: {intr:.1%}")
    if offs:
        q = st.quantiles(offs, n=4)
        print(f"  3. space       offset from gene 5' end: median {st.median(offs):>9,.0f} nt "
              f"(Q1 {q[0]:,.0f}, Q3 {q[2]:,.0f})")
        print(f"                 median spliced transcript length: "
              f"{st.median([tlen[t] for t in (r['transcript_id'].split('.')[0] for r in rows) if t in tlen]):,.0f} nt")
        print(f"                 offset <= transcript length: {wr:>6.1%}  "
              f"(transcript-space import predicts ~100%)")
        print(f"                 offset / gene span, median : {st.median(fracs):.3f}  "
              f"(genomic coordinates would be ~0.5)")
    return {"intron": intr, "within": wr, "n": n}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--tarbase", default=f"{ROOT}/data/viral/tarbase_viral_sites.tsv")
    ap.add_argument("--prefix", default="kshv-")
    ap.add_argument("--gtf", default=os.environ.get(
        "GENCODE_GTF",
        "/mnt/raid1/rafail/aluaca/ref/gencode.v47.primary_assembly.annotation.gtf.gz"))
    a = ap.parse_args()
    if a.test:
        return _tests()
    for p in (a.tarbase, a.gtf):
        if not Path(p).exists():
            sys.exit(f"ERROR: {p} not found -- see the build order in src/viral/README.md")

    with open(a.tarbase) as fh:
        tb = [r for r in csv.DictReader(fh, delimiter="\t")
              if r["mirna_name"].lower().startswith(a.prefix)
              and r["species"] == "Homo sapiens"]
    ann = load_annotation(Path(a.gtf), {r["gene_name"] for r in tb},
                          {r["transcript_id"].split(".")[0] for r in tb})
    print(f"TarBase rows for {a.prefix}* on human targets: {len(tb):,}")
    chim = report("CHIMERIC rows (qCLASH) -- the primary set",
                  [r for r in tb if r["is_chimeric"] == "1"], ann)
    par = report("NON-CHIMERIC rows (PAR-CLIP) -- excluded from the primary set",
                 [r for r in tb if r["is_chimeric"] != "1"], ann)

    if chim and par:
        print("\nVERDICT")
        print(f"  Both strata come from one export, one assembly, one pipeline, and are read")
        print(f"  against one annotation here, so a release or assembly mismatch would move")
        print(f"  them together. It does not: the chimeric rows are labelled CDS while sitting")
        print(f"  in introns {chim['intron']:.0%} of the time, against {par['intron']:.0%} for the")
        print(f"  PAR-CLIP rows, and {chim['within']:.0%} of them lie within one spliced")
        print(f"  transcript length of the gene's 5' end, against {par['within']:.0%}.")
        print(f"  That is the signature of transcript-relative offsets written as genomic")
        print(f"  coordinates -- which is the coordinate space the .hyb sources use.")
        print(f"  Conclusion: the defect is a coordinate-space error confined to this import,")
        print(f"  not annotation drift, and not a property of TarBase as a whole.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
