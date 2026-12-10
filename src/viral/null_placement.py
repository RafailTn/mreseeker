#!/usr/bin/env python3
"""Do stated MRE coordinates carry information about where the chimeric reads are?

"X% of sites fall within 50 nt of a read footprint" is uninterpretable on its own: the
achievable rate depends on how long the gene is and how many footprints it carries. A
20 kb gene with forty footprints is easy to hit by accident; a 200 kb gene with one is
not. So every agreement rate here is reported against an explicit null -- a position drawn
uniformly at random from the same gene, scored by the same rule.

The null is computed **exactly**, not by sampling:

    P(random position in gene is within t of some footprint)
        = |union_x [x-t, x+t]  intersected with  [gene_lo, gene_hi]| / gene_length

averaged over rows. Sampling was tried first and gave answers that differed between
implementations; the closed form removes the RNG and is unit-tested below, which is why it
is the one that ships. ``--monte-carlo`` re-runs the same quantity by sampling as a
cross-check.

What this does and does not establish
-------------------------------------
It measures **agreement between two renderings of one experiment**, not error in either.
A TarBase row sitting far from every footprint may be a genuine second site that qCLASH
did not capture, since qCLASH is not saturating. What the null adds is the ability to say
whether the stated positions are closer to the reads *than chance would put them*, which
is a statement about information content and is well defined even when correspondence
between individual rows and individual footprints is not.

    python3 src/viral/null_placement.py --test      # unit tests, no data needed
    python3 src/viral/null_placement.py             # the real comparison
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
THRESHOLDS = (50, 500, 5_000)


# --------------------------------------------------------------------- the null
def covered(centres: list[int], t: int, lo: int, hi: int) -> int:
    """Number of integer positions in [lo, hi] within *t* of some centre.

    Intervals are clipped to the gene before the union, which matters when a footprint
    sits near a gene end: counting the part that falls outside would inflate the null and
    flatter whichever source is being tested.
    """
    iv = []
    for x in centres:
        a, b = max(x - t, lo), min(x + t, hi)
        if a <= b:
            iv.append((a, b))
    if not iv:
        return 0
    iv.sort()
    total = 0
    cs, ce = iv[0]
    for s, e in iv[1:]:
        if s > ce + 1:                      # +1: [1,2] and [3,4] are contiguous in ints
            total += ce - cs + 1
            cs, ce = s, e
        else:
            ce = max(ce, e)
    return total + ce - cs + 1


def null_rate(centres: list[int], t: int, lo: int, hi: int) -> float:
    """P(uniform random integer position in [lo, hi] lands within t of a centre)."""
    span = hi - lo + 1
    return covered(centres, t, lo, hi) / span if span > 0 else 0.0


# --------------------------------------------------------------------- unit tests
def _tests() -> int:
    bad = 0

    def chk(label, got, want, tol=1e-9):
        nonlocal bad
        ok = abs(got - want) <= tol
        bad += not ok
        print(f"  {'PASS' if ok else 'FAIL'}  {label}: got {got!r}, want {want!r}")

    # One footprint, well inside: [450,550] is 101 positions of 1001.
    chk("single centre, interior", covered([500], 50, 0, 1000), 101)
    chk("  as a rate", null_rate([500], 50, 0, 1000), 101 / 1001)
    # At the left edge: half the interval is outside the gene and must not be counted.
    chk("single centre, at lo", covered([0], 50, 0, 1000), 51)
    chk("single centre, at hi", covered([1000], 50, 0, 1000), 51)
    # Overlapping intervals must union, not double-count: [50,200] = 151.
    chk("two overlapping", covered([100, 150], 50, 0, 1000), 151)
    # Disjoint intervals add: 101 + 101.
    chk("two disjoint", covered([100, 900], 50, 0, 1000), 202)
    # Exactly abutting in integer space: [50,150] and [151,251] -> one run of 202.
    chk("two abutting", covered([100, 201], 50, 0, 1000), 202)
    # Duplicate centres must not double-count.
    chk("duplicate centres", covered([500, 500, 500], 50, 0, 1000), 101)
    # t large enough to cover the gene -> rate 1.
    chk("t covers gene", null_rate([500], 10_000, 0, 1000), 1.0)
    # No centres -> rate 0.
    chk("no centres", null_rate([], 50, 0, 1000), 0.0)
    # Degenerate gene of one base.
    chk("single-base gene", null_rate([7], 50, 7, 7), 1.0)

    # Monte Carlo agreement. Two configurations: one sparse, one CLUSTERED. The
    # clustered case is the discriminating one -- with scattered centres the union of
    # intervals is close to their sum, so a sampler that draws a fresh position per
    # centre still agrees by accident; with overlapping centres it does not.
    rng = random.Random(0)
    lo, hi = 0, 20_000
    sparse = [rng.randint(lo, hi) for _ in range(7)]
    clustered = [10_000 + d for d in (0, 5, 9, 14, 20, 23, 31, 40, 44, 51, 60, 73)]
    for label, cs in (("sparse", sparse), ("clustered", clustered)):
        for t in (50, 500):
            exact = null_rate(cs, t, lo, hi)
            hits = 0
            for _ in range(200_000):
                p = rng.randint(lo, hi)
                hits += min(abs(p - x) for x in cs) <= t
            mc = hits / 200_000
            ok = abs(exact - mc) < 0.004
            bad += not ok
            print(f"  {'PASS' if ok else 'FAIL'}  monte-carlo {label} t={t}: "
                  f"exact {exact:.5f} vs sampled {mc:.5f}")
    # The clustered case must also be far from the naive sum-of-intervals value, or the
    # test above proves nothing.
    naive = len(clustered) * (2 * 50 + 1) / (hi - lo + 1)
    chk("clustered union is well below sum of intervals",
        null_rate(clustered, 50, lo, hi) < naive / 3, True)

    print("ALL TESTS PASS" if not bad else f"{bad} TEST(S) FAILED")
    return 1 if bad else 0


# --------------------------------------------------------------------- data
def gene_spans(gtf: Path, want: set[str]) -> dict[str, tuple[int, int]]:
    """Longest GENCODE span per gene symbol. Longest is the conservative choice: a bigger
    gene makes the null *easier* to beat, so it cannot manufacture a low null rate."""
    span: dict[str, tuple[int, int]] = {}
    with gzip.open(gtf, "rt") as fh:
        for line in fh:
            if line[0] == "#":
                continue
            f = line.split("\t", 9)
            if f[2] != "gene":
                continue
            i = f[8].find('gene_name "')
            if i < 0:
                continue
            g = f[8][i + 11:f[8].find('"', i + 11)]
            if g not in want:
                continue
            s, e = int(f[3]), int(f[4])
            if g not in span or e - s > span[g][1] - span[g][0]:
                span[g] = (s, e)
    return span


def rows(path: Path, kshv_only: bool = True) -> list[dict]:
    with open(path) as fh:
        out = list(csv.DictReader(fh, delimiter="\t"))
    return [r for r in out if r["mirna_name"].lower().startswith("kshv")] if kshv_only else out


def compare(name: str, test, foot: dict, span: dict, mc: int = 0) -> None:
    """Observed agreement vs the exact within-gene null, per threshold."""
    obs = {t: 0 for t in THRESHOLDS}
    null = {t: 0.0 for t in THRESHOLDS}
    n = 0
    mc_hits = {t: 0 for t in THRESHOLDS}
    rng = random.Random(0)
    for r in test:
        key = (r["mirna_id"], r["gene_name"])
        cs = foot.get(key)
        sp = span.get(r["gene_name"])
        if not cs or not sp:
            continue
        lo, hi = sp
        c = (int(r["mre_start"]) + int(r["mre_end"])) // 2
        d = min(abs(c - x) for x in cs)
        n += 1
        for t in THRESHOLDS:
            obs[t] += d <= t
            null[t] += null_rate(cs, t, lo, hi)
            if mc:
                # The position must be drawn ONCE per sample and then compared to every
                # footprint. Drawing inside the generator over `cs` gives each footprint
                # its own position and silently inflates the null wherever footprints
                # cluster -- see the clustered-centres unit test.
                for _ in range(mc):
                    p = rng.randint(lo, hi)
                    mc_hits[t] += min(abs(p - x) for x in cs) <= t
    if n == 0:
        print(f"{name}: no comparable rows")
        return
    print(f"\n{name}   n = {n:,} sites")
    print(f"   {'within':>9} {'observed':>10} {'null':>10} {'enrichment':>12}"
          + (f" {'null (MC)':>10}" if mc else ""))
    for t in THRESHOLDS:
        o, e = obs[t] / n, null[t] / n
        line = (f"   {t:>7,}nt {o:>9.2%} {e:>9.2%} "
                f"{o / e if e else float('inf'):>11.2f}x")
        if mc:
            line += f" {mc_hits[t] / (n * mc):>9.2%}"
        print(line)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="store_true", help="run unit tests and exit")
    ap.add_argument("--monte-carlo", type=int, default=0, metavar="N",
                    help="also estimate the null by sampling N positions per site")
    ap.add_argument("--hyb", default=f"{ROOT}/data/viral/kshv_hyb_sites.tsv")
    ap.add_argument("--tarbase", default=f"{ROOT}/data/viral/tarbase_viral_sites.tsv")
    ap.add_argument("--microt", default=f"{ROOT}/data/viral/microt_sites.tsv")
    ap.add_argument("--gtf", default=os.environ.get(
        "GENCODE_GTF",
        "/mnt/raid1/rafail/aluaca/ref/gencode.v47.primary_assembly.annotation.gtf.gz"))
    a = ap.parse_args()

    if a.test:
        return _tests()

    for p in (a.hyb, a.tarbase, a.microt, a.gtf):
        if not Path(p).exists():
            sys.exit(f"ERROR: {p} not found -- see the build order in src/viral/README.md")

    hy = rows(Path(a.hyb))
    tb = [r for r in rows(Path(a.tarbase)) if r["species"] == "Homo sapiens"]
    mt = rows(Path(a.microt))

    foot: dict[tuple, list[int]] = collections.defaultdict(list)
    for r in hy:
        foot[(r["mirna_id"], r["gene_name"])].append(
            (int(r["mre_start"]) + int(r["mre_end"])) // 2)

    want = {r["gene_name"] for r in tb} | {r["gene_name"] for r in hy} | \
           {r["gene_name"] for r in mt}
    span = gene_spans(Path(a.gtf), want)
    print(f"gene spans from {Path(a.gtf).name}: {len(span):,} of {len(want):,} symbols")

    chim = [r for r in tb if r["is_chimeric"] == "1"]
    par = [r for r in tb if r["is_chimeric"] != "1"]
    prov = collections.Counter((r["method"], r["pubmed_id"], r["cell_line"]) for r in chim)
    print("provenance of the chimeric TarBase rows (the primary set):")
    for k, v in prov.most_common():
        print(f"   {v:>6,}  {k[0]}  PMID {k[1]}  {k[2]}")

    compare("TarBase chimeric (qCLASH; SAME study, cells and reads as the hybrids)",
            chim, foot, span, a.monte_carlo)
    compare("TarBase non-chimeric (PAR-CLIP; different studies and cell lines)",
            par, foot, span, a.monte_carlo)
    compare("microT-CNN published sites (their Hyb+RNAup re-analysis)",
            mt, foot, span, a.monte_carlo)

    print("\nRead the enrichment column, not the raw rate: the raw rate depends on gene\n"
          "length and footprint density, the enrichment does not. Enrichment near 1 means\n"
          "the stated coordinates are no closer to the reads than a random position in the\n"
          "same gene. This measures agreement between two renderings of one experiment,\n"
          "not error: qCLASH is not saturating, so a site far from every footprint may be\n"
          "a real site that went uncaptured.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
