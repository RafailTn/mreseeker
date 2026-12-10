#!/usr/bin/env python3
"""Recompute a site set's region label (``gene_location``) from GENCODE v47.

Region labels arrive with their source. TarBase supplies its own; microT-CNN's published
sheet supplies labels derived from **Ensembl v100**, the release that paper states it used.
The hybrid sets are labelled from GENCODE v47 here. Reading a CDS : 3'UTR ratio across
those sets therefore mixes annotations, and ~11% of microT-CNN's CDS-labelled sites fall in
a v47 intron.

This script rewrites ``gene_location`` in a ``*_meta.tsv`` from v47, so every set can be
stratified on one annotation. It touches **only** that column: the MRE coordinates, the
windows cut from them and the twin pairing are untouched, so predictions already computed
stay valid. Re-run ``make_negatives.py`` afterwards to refresh the row-aligned strata
sidecar, then ``eval_viral.py score``; the ``*_twin.tsv`` it rewrites must come out
byte-identical, and the caller is expected to check that.

Labels follow the vocabulary the rest of the folder uses: ``CDS``, ``3UTR``, ``5UTR``,
``noncoding``, plus ``intron`` for a coordinate that lies in no exon of its transcript.

    python3 src/viral/restratify_v47.py --meta data/viral/microt_meta.tsv --dry-run
    python3 src/viral/restratify_v47.py --meta data/viral/microt_meta.tsv
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def load(gtf: Path, txs: set[str]):
    """Per-transcript exon list, CDS list and strand, for the transcripts we need."""
    exons = collections.defaultdict(list)
    cds = collections.defaultdict(list)
    strand: dict[str, str] = {}
    with gzip.open(gtf, "rt") as fh:
        for line in fh:
            if line[0] == "#":
                continue
            f = line.split("\t", 9)
            if f[2] not in ("exon", "CDS"):
                continue
            j = f[8].find('transcript_id "')
            if j < 0:
                continue
            t = f[8][j + 15:f[8].find('"', j + 15)].split(".")[0]
            if t not in txs:
                continue
            (exons if f[2] == "exon" else cds)[t].append((int(f[3]), int(f[4])))
            strand[t] = f[6]
    return exons, cds, strand


def region_of(p: int, t: str, exons, cds, strand) -> str | None:
    """v47 region of genomic position *p* on transcript *t*, or None if unknowable."""
    ex = exons.get(t)
    if not ex:
        return None
    if not any(a <= p <= b for a, b in ex):
        return "intron"
    cd = cds.get(t)
    if not cd:
        return "noncoding"
    if any(a <= p <= b for a, b in cd):
        return "CDS"
    lo, hi = min(a for a, _ in cd), max(b for _, b in cd)
    plus = strand.get(t, "+") == "+"
    before = p < lo if plus else p > hi
    return "5UTR" if before else "3UTR"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--dry-run", action="store_true",
                    help="report the confusion matrix and write nothing")
    ap.add_argument("--gtf", default=os.environ.get(
        "GENCODE_GTF",
        "/mnt/raid1/rafail/aluaca/ref/gencode.v47.primary_assembly.annotation.gtf.gz"))
    a = ap.parse_args()
    meta = Path(a.meta)
    if not meta.exists():
        sys.exit(f"ERROR: {meta} not found")

    with open(meta) as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        cols, rows = rd.fieldnames, list(rd)
    for need in ("gene_location", "transcript_id", "mre_start", "mre_end"):
        if need not in cols:
            sys.exit(f"ERROR: {meta} has no '{need}' column")

    exons, cds, strand = load(Path(a.gtf), {r["transcript_id"].split(".")[0] for r in rows})
    conf: collections.Counter = collections.Counter()
    changed = unknown = 0
    for r in rows:
        p = (int(r["mre_start"]) + int(r["mre_end"])) // 2
        new = region_of(p, r["transcript_id"].split(".")[0], exons, cds, strand)
        old = r["gene_location"]
        if new is None:
            unknown += 1
            new = old                       # transcript retired: keep the source's label
        conf[(old, new)] += 1
        changed += new != old
        r["gene_location"] = new

    print(f"{meta.name}: {len(rows):,} rows, {changed:,} relabelled "
          f"({changed / max(len(rows), 1):.1%}), {unknown:,} kept (transcript absent from v47)")
    print("  source label -> v47 label:")
    for (o, n), v in conf.most_common():
        print(f"     {o:>10} -> {n:<10} {v:>7,}{'   (unchanged)' if o == n else ''}")
    if a.dry_run:
        print("  --dry-run: nothing written")
        return 0

    shutil.copy2(meta, meta.with_suffix(".tsv.preV47"))
    tmp = meta.with_suffix(".tsv.tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(meta)
    print(f"  -> {meta}  (previous kept as {meta.name}.preV47)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
