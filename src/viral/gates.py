"""Validity checks for the viral site table, kept separate so they can be re-run alone.

Two independent questions, because they fail in different ways:

* **Are the coordinates right?**  ``gene_containment`` asks whether each MRE falls inside
  the GENCODE span of the gene TarBase assigns it to. This tests the genome build, the
  chromosome naming and the coordinate base all at once, and it does not depend on any
  assumption about binding. It is the hard gate.
* **Is the miRNA-to-site assignment right?**  ``seed_enrichment`` compares the canonical
  seed-site rate of the true miRNA against the same windows scored with shuffled miRNAs.
  An absolute rate is *not* usable as a gate: Manakov's own positives only reach 0.37, and
  viral qCLASH sites are far more non-canonical still. Enrichment over the shuffle is what
  carries information.
"""
from __future__ import annotations

import gzip
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sites import sites  # noqa: E402

GTF = os.environ.get("GENCODE_GTF",
                     "/mnt/raid1/rafail/aluaca/ref/gencode.v47.primary_assembly.annotation.gtf.gz")


def gene_spans(gene_ids: set[str], gtf: str = GTF) -> dict[str, tuple[str, int, int, str]]:
    """``{unversioned gene id: (chrom, start, end, strand)}`` from a GENCODE GTF."""
    want = {g.split(".")[0] for g in gene_ids}
    out: dict[str, tuple[str, int, int, str]] = {}
    with gzip.open(gtf, "rt") as fh:
        for line in fh:
            if line[0] == "#":
                continue
            f = line.split("\t")
            if f[2] != "gene":
                continue
            gid = f[8].split('gene_id "')[1].split('"')[0].split(".")[0]
            if gid in want:
                out[gid] = (f[0], int(f[3]), int(f[4]), f[6])
    return out


def gene_containment(df, gtf: str = GTF) -> tuple[int, int, list[str]]:
    """How many MREs lie inside their own gene. Returns ``(ok, tested, examples_failing)``."""
    spans = gene_spans(set(df.gene_id.astype(str)), gtf)
    ok = tested = 0
    bad = []
    for gid, chrom, start in zip(df.gene_id.astype(str), df.chromosome, df.mre_start.astype(int)):
        sp = spans.get(gid.split(".")[0])
        if sp is None:
            continue
        tested += 1
        if sp[0] == chrom and sp[1] <= start <= sp[2]:
            ok += 1
        elif len(bad) < 5:
            bad.append(f"{gid} {chrom}:{start} not in {sp[0]}:{sp[1]}-{sp[2]}")
    return ok, tested, bad


def seed_enrichment(windows, mirnas, decoys, n_shuffle: int = 5, seed: int = 0):
    """``(true_rate, shuffled_rate)``: canonical-site rate with the real vs random miRNAs."""
    rng = random.Random(seed)
    windows, mirnas = list(windows), list(mirnas)
    if not windows:
        return 0.0, 0.0
    true = sum(bool(sites(w, m)) for w, m in zip(windows, mirnas)) / len(windows)
    shuf = [sum(bool(sites(w, rng.choice(decoys))) for w in windows) / len(windows)
            for _ in range(n_shuffle)]
    return true, sum(shuf) / len(shuf)
