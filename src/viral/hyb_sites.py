#!/usr/bin/env python3
"""qCLASH hybrid tables -> the site schema the rest of src/viral/ already reads.

Where this sits. The TarBase arm of this benchmark is a *curated export* of two qCLASH
studies; microT-CNN's set is a further filtering of the same evidence through Hyb+RNAup.
This script goes to the authors' own chimeric-read calls, which is the least-processed
form the data exists in, so the curation axis of panel (b) gains its unfiltered end.

The source is GEO GSE101978 (Gay et al. 2018, PMID 29386283): nine `.hyb` tables from
latently infected TIVE-EX-LTC endothelial cells -- three uninfected (UI), three wild-type
KSHV (WT) and three carrying a KSHV mutant lacking miR-K12-11/11* (D11). Those last two
groups are why this arm is worth the work: see "What the libraries buy" below.

The `.hyb` format, 15 tab-separated fields and no header::

    6008_59  TTAATGCTTAGCCTGTGTCC...  .  kshv-miR-K12-11  1 22 1 22 7.5e-04 \
        ENSG00000240155_ENST00000482877_AC114498-1_pseudo  23 49 8 34 1.2e-06

id, chimeric read, folding energy, then five fields per half: name, span **in the read**,
span **in the reference**, e-value. The id's suffix is the number of identical reads
collapsed into that entry, which is this arm's read-support weight.

Two things in there are not what they appear, and both were established by measurement
rather than assumption (see the gates below):

1. **The reference spans cannot be trusted.** They are 1-based inclusive -- base 0 beats
   base 1 by 0.398 to 0.003 on concordance -- but they were computed against an older
   Ensembl cDNA release, and only **37.5%** of target halves sit at the stated position in
   GENCODE v47. The target half is nevertheless **findable somewhere** in the v47
   transcript 94.9% of the time, with offsets scattered well past +/-50 nt: transcript 5'
   ends moved between releases. So this script **re-anchors every site by searching for
   the read's own target half in the transcript** and ignores the stated coordinate except
   as a tie-breaker among repeated matches. The read is the evidence; the coordinate is
   someone's arithmetic against a reference we no longer have.

2. **The miRNA names are pre-2010 miRBase.** `kshv-miR-K12-12*`, not
   `kshv-miR-K12-12-3p`, and no MIMAT accession -- while `build_windows.py` joins miRBase
   sequences on MIMAT. Names are therefore resolved **by sequence**: the miRNA half of the
   read is matched against miRBase v22.1 matures, so `-5p` versus `-3p` is settled by what
   was actually sequenced instead of by guessing at historical nomenclature.

What the libraries buy
----------------------
* **UI and WT human-miRNA hybrids** (`--host-out`) are a host control matched on protocol,
  cell line, library prep and read-support rule -- everything except which organism
  encodes the miRNA. The existing `host_twin` control pools two publications through
  TarBase; this one is matched on the thing the "curation, not the virus" claim turns on.
* **D11 is a knockout provenance check.** miR-K12-11 hybrids must be abundant in WT and
  absent in D11. The summary prints that table, and it is the one check in this folder
  that a wet-lab experiment, not a shuffle, has to pass:
  WT 901/1336/2234 against D11 4/0/7 and UI 0/4/14.

Usage
-----
    python3 src/viral/hyb_sites.py --hyb 'data/viral/hyb/kshv/*.hyb.txt.gz' \\
        --mirna-prefixes kshv- --out data/viral/kshv_hyb_sites.tsv \\
        --host-out data/viral/hosthyb_sites.tsv

Another dataset needs its own provenance and no knockout check. The EBV CLASH libraries
of Ungerleider 2021 (GSE147228), one cell line at a time::

    python3 src/viral/hyb_sites.py --hyb 'data/viral/sra_ebv_clash/SRR113513{68,69,70}.hyb' \\
        --mirna-prefixes ebv- --study ungerleider2021-snu719 --ko-groups '' \\
        --out data/viral/ebv_clash/snu719_sites.tsv \\
        --host-out data/viral/ebv_clash/snu719_host.tsv

then, unchanged downstream::

    python3 src/viral/build_windows.py --sites data/viral/kshv_hyb_sites.tsv \\
        --out data/viral/kshv_hyb_positives.tsv --meta data/viral/kshv_hyb_meta.tsv \\
        --mirna-prefixes kshv-
    python3 src/viral/make_negatives.py --positives data/viral/kshv_hyb_positives.tsv \\
        --meta data/viral/kshv_hyb_meta.tsv --prefix kshv_hyb --only twin
"""
from __future__ import annotations

import argparse
import csv
import glob
import gzip
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from genome import Fasta, revcomp          # noqa: E402
from transcripts import Transcripts        # noqa: E402

ROOT = _HERE.parent.parent

# Same column set fetch_tarbase_viral.py writes, so build_windows.py cannot tell the
# difference between a TarBase row and a hybrid row.
FIELDS = ["mirna_name", "mirna_id", "gene_name", "gene_id", "chromosome", "mre_start",
          "mre_end", "strand", "gene_location", "transcript_id", "regulation", "validation",
          "method", "method_type", "cell_line", "tissue", "treatment", "pubmed_id", "year",
          "first_author", "mre_id", "species", "micro_tscore", "is_chimeric",
          "n_reads", "n_libraries", "spans_junction", "biotype"]

# Target halves look like ENSG…_ENST…_SYMBOL_biotype; miRNA halves never do.
TARGET_RE = re.compile(r"^(ENSG[0-9]+)_(ENST[0-9]+)_(.+)_([A-Za-z0-9-]+)$")

# Biotypes that are a messenger RNA. Everything else is kept out of the primary set:
# TarBase's gene_location vocabulary (3UTR/CDS/5UTR) only means something on an mRNA, and
# the benchmark's region strata are defined on it.
MRNA_BIOTYPES = {"mRNA", "pr-tr"}

# Provenance written onto every site. One entry per (publication, cell line), chosen with
# `--study`: the fields land in the benchmark's own metadata columns, so a wrong entry
# mislabels the stratum rather than merely annotating it. `gay2018` is the default so the
# KSHV outputs stay byte-identical to what the committed results were built from.
STUDIES = {
    "gay2018": {"pubmed_id": "29386283", "year": "2018", "first_author": "Gay",
                "method": "qCLASH", "method_type": "chimeric",
                "cell_line": "TIVE-EX-LTC", "tissue": "endothelial",
                "species": "Homo sapiens"},
    "ungerleider2021-snu719": {
        "pubmed_id": "33956915", "year": "2021", "first_author": "Ungerleider",
        "method": "CLASH", "method_type": "chimeric", "cell_line": "SNU719",
        "tissue": "gastric", "species": "Homo sapiens"},
    "ungerleider2021-akata": {
        "pubmed_id": "33956915", "year": "2021", "first_author": "Ungerleider",
        "method": "CLASH", "method_type": "chimeric", "cell_line": "Akata",
        "tissue": "B cell", "species": "Homo sapiens"},
}


# ----------------------------------------------------------------- miRBase, by sequence
def mirbase(path: Path, prefixes: tuple[str, ...]) -> list[tuple[str, str, str]]:
    """``(name, MIMAT, DNA sequence)`` for the requested organisms."""
    out, name, acc = [], None, None
    for line in Path(path).read_text().splitlines():
        if line.startswith(">"):
            p = line[1:].split()
            name, acc = (p[0], p[1] if len(p) > 1 else "")
        elif name is not None:
            if name.startswith(prefixes):
                out.append((name, acc, line.strip().upper().replace("U", "T")))
            name = None
    return out


def _mism(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


class MirnaResolver:
    """Map a sequenced miRNA half to a miRBase accession.

    The hybrid tables carry legacy names (`…-12*`) and no accession, so the join key the
    pipeline needs has to be recovered. Matching on sequence rather than on name is not
    just convenient: `-5p` and `-3p` of the same hairpin differ in sequence but their
    legacy names (`miR-K12-12` / `miR-K12-12*`) do not map onto that split reliably, and
    a name-based guess would mis-assign the arm -- and with it the seed, which is the
    quantity the whole seed-novelty stratification rests on.

    A read half matches a mature when one is a prefix of the other over at least
    ``min_overlap`` bases with at most one mismatch; the longest such overlap wins.
    """

    def __init__(self, matures: list[tuple[str, str, str]], min_overlap: int = 18):
        self.matures = matures
        self.min_overlap = min_overlap
        self._cache: dict[str, tuple[str, str] | None] = {}
        self.index: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        for name, acc, seq in matures:
            self.index[seq[:10]].append((name, acc, seq))

    def resolve(self, half: str) -> tuple[str, str] | None:
        """``(name, MIMAT)`` for a read's miRNA half, or None."""
        if half in self._cache:
            return self._cache[half]
        best = None
        best_n = 0
        for name, acc, seq in self.index.get(half[:10], ()):
            n = min(len(half), len(seq))
            if n >= self.min_overlap and _mism(half[:n], seq[:n]) <= 1 and n > best_n:
                best, best_n = (name, acc), n
        if best is None:                      # fall back to a full scan: 5' is not exact
            for name, acc, seq in self.matures:
                n = min(len(half), len(seq))
                if n >= self.min_overlap and _mism(half[:n], seq[:n]) <= 1 and n > best_n:
                    best, best_n = (name, acc), n
        if len(self._cache) > 500_000:
            self._cache.clear()
        self._cache[half] = best
        return best


# ---------------------------------------------------------------- transcript sequences
class TxSeq:
    """Spliced transcript sequences, cut from hg38 on demand and cached."""

    def __init__(self, tx: Transcripts, fa: Fasta, cap: int = 60_000):
        self.tx, self.fa, self.cap = tx, fa, cap
        self._c: dict[str, str] = {}

    def get(self, enst: str) -> str:
        s = self._c.get(enst)
        if s is None:
            t = self.tx.get(enst)
            if t is None:
                return ""
            parts = []
            for lo, hi in t.exons:
                g = self.fa.fetch(t.chrom, lo, hi)
                parts.append(g if t.strand == "+" else revcomp(g))
            s = "".join(parts)
            if len(self._c) > self.cap:
                self._c.clear()
            self._c[enst] = s
        return s


def anchor(seq: str, half: str, hint: int) -> int:
    """1-based start of *half* in *seq*, nearest to *hint*, or -1.

    Repeated sequence can place a 25-mer in a transcript more than once; the stated
    coordinate is wrong in absolute terms but still roughly right in relative terms, so it
    is the right tie-breaker.
    """
    j = seq.find(half)
    if j < 0:
        return -1
    best, bestd = j, abs(j + 1 - hint)
    while True:
        j = seq.find(half, j + 1)
        if j < 0:
            break
        d = abs(j + 1 - hint)
        if d < bestd:
            best, bestd = j, d
    return best + 1


# ------------------------------------------------------------------------------- reading
def hyb_rows(path: str):
    """Yield ``(read_count, read_seq, (name, rs, re, ts, te))`` per half, per line."""
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) < 15:
                continue
            try:
                count = int(f[0].rsplit("_", 1)[1])
            except (IndexError, ValueError):
                count = 1
            halves = []
            for i in (3, 9):
                try:
                    halves.append((f[i], int(f[i + 1]), int(f[i + 2]),
                                   int(f[i + 3]), int(f[i + 4])))
                except ValueError:
                    halves = []
                    break
            if halves:
                yield count, f[1].upper(), halves


def library_of(path: str, groups: tuple[str, ...]) -> str:
    """The library group a file belongs to, from its name.

    For Gay's GEO files that is `UI` / `WT` / `D11`, which the knockout check needs. A
    file whose name carries no group falls back to its own stem, so that `n_libraries`
    still counts the libraries a site was seen in (datasets without library groups --
    EBV CLASH runs, say -- are one file per library).
    """
    if groups:
        m = re.search(r"_(" + "|".join(map(re.escape, groups)) + r")_", Path(path).name)
        if m:
            return m.group(1)
    stem = Path(path).name
    while True:                                   # .hyb.txt.gz -> stem, one suffix a pass
        stripped = re.sub(r"\.(hyb|txt|gz)$", "", stem)
        if stripped == stem:
            return stem
        stem = stripped


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hyb", nargs="+", required=True,
                    help="`.hyb` files, or globs (quote them so the shell keeps them).")
    ap.add_argument("--mature", default=f"{ROOT}/data/viral/ref/mature.fa")
    ap.add_argument("--mirna-prefixes", default="kshv-,ebv-",
                    help="miRBase organism prefixes that count as the viral set.")
    ap.add_argument("--host-prefix", default="hsa-",
                    help="Prefix of the host miRNAs routed to --host-out.")
    ap.add_argument("--out", default=f"{ROOT}/data/viral/kshv_hyb_sites.tsv")
    ap.add_argument("--host-out", default="",
                    help="Where to write the host-miRNA sites. Empty = do not build them.")
    ap.add_argument("--min-reads", default="1,2",
                    help="Comma-separated read-support tiers. The first goes to --out, "
                         "each other to <stem>_min<N>.tsv. One parse, several tiers: read "
                         "support is the least arbitrary knob on this data, so both ends "
                         "of it belong on panel (b)'s curation axis. The papers' own "
                         "criterion is 2; 1 keeps everything.")
    ap.add_argument("--mrna-only", type=int, default=1,
                    help="1 = keep only mRNA-biotype targets, where 3UTR/CDS is defined.")
    ap.add_argument("--study", default="gay2018", choices=sorted(STUDIES),
                    help="Which publication and cell line these hybrids come from. The "
                         "fields are written onto every site, so pick the one that "
                         "matches the files in --hyb.")
    ap.add_argument("--ko-groups", default="UI,WT,D11",
                    help="Library groups to read out of the file names, for the knockout "
                         "provenance check. Empty = this dataset has no such groups, so "
                         "skip the check (EBV CLASH has no knockout equivalent).")
    ap.add_argument("--ko-mirna", default="K12-11",
                    help="The miRNA deleted in the last --ko-groups group. Its hybrids "
                         "must be >10x more abundant in the second group than the last.")
    ap.add_argument("--gate-anchor", type=float, default=0.80,
                    help="Minimum fraction of target halves located in their transcript.")
    ap.add_argument("--limit", type=int, default=0, help="Stop after N lines (smoke test).")
    args = ap.parse_args()
    study = STUDIES[args.study]
    ko_groups = tuple(g for g in args.ko_groups.split(",") if g.strip())

    paths = [p for pat in args.hyb for p in sorted(glob.glob(pat))] or []
    if not paths:
        sys.exit(f"ERROR: no files matched {args.hyb}")
    print(f"{len(paths)} hybrid files")

    viral = MirnaResolver(mirbase(Path(args.mature),
                                  tuple(args.mirna_prefixes.split(","))))
    host = (MirnaResolver(mirbase(Path(args.mature), (args.host_prefix,)))
            if args.host_out else None)
    print(f"miRBase: {len(viral.matures)} viral matures"
          + (f", {len(host.matures)} host matures" if host else ""))

    tx = Transcripts()
    txseq = TxSeq(tx, Fasta())
    print(f"{len(tx)} GENCODE transcripts indexed")

    # site key -> aggregated record. The same MRE recurs across reads and libraries; the
    # read count is the evidence weight and must be summed, not counted once.
    agg: dict[tuple, dict] = {}
    hostagg: dict[tuple, dict] = {}
    n_lines = n_viral = n_host = 0
    n_absent = n_noanchor = n_anchored = n_nonmrna = 0
    ko = defaultdict(Counter)          # group -> miRNA -> reads, for the knockout check
    biotypes = Counter()

    for path in paths:
        lib = library_of(path, ko_groups)
        before = n_anchored
        for count, read, halves in hyb_rows(path):
            n_lines += 1
            if args.limit and n_lines > args.limit:
                break
            # Which half is the target? The target name has the ENSG_ENST_SYM_biotype
            # shape; a miRNA name never does.
            tgt = mir = None
            for h in halves:
                if TARGET_RE.match(h[0]):
                    tgt = h
                else:
                    mir = h
            if tgt is None or mir is None:
                continue
            m = TARGET_RE.match(tgt[0])
            gene_id, enst, sym, biotype = m.groups()

            mir_half = read[mir[1] - 1:mir[2]]
            hit = viral.resolve(mir_half)
            which = "viral"
            if hit is None and host is not None:
                hit = host.resolve(mir_half)
                which = "host"
            if hit is None:
                continue
            name, acc = hit
            if which == "viral":
                n_viral += 1
                if lib in ko_groups:
                    ko[lib][name] += count
            else:
                n_host += 1

            biotypes[biotype] += 1
            if args.mrna_only and biotype not in MRNA_BIOTYPES:
                n_nonmrna += 1
                continue

            t = tx.get(enst)
            if t is None:
                n_absent += 1
                continue
            seq = txseq.get(enst)
            half = read[tgt[1] - 1:tgt[2]]
            if len(half) < 10:
                continue
            t1 = anchor(seq, half, tgt[3])
            if t1 < 0:
                n_noanchor += 1
                continue
            n_anchored += 1
            t2 = t1 + len(half) - 1
            g = t.span_to_genome(t1, t2)
            if g is None:
                continue
            lo, hi, junction = g
            region = t.region((t1 + t2) // 2)

            key = (acc, t.chrom, lo, hi, t.strand)
            store = agg if which == "viral" else hostagg
            rec = store.get(key)
            if rec is None:
                rec = store[key] = {
                    "mirna_name": name, "mirna_id": acc,
                    "gene_name": t.gene_name, "gene_id": t.gene_id,
                    "chromosome": t.chrom,
                    # 1-based inclusive, matching build_windows.py's --one-based default.
                    "mre_start": lo + 1, "mre_end": hi,
                    "strand": "Plus" if t.strand == "+" else "Minus",
                    "gene_location": region, "transcript_id": enst,
                    "regulation": "", "validation": "",
                    "mre_id": f"hyb:{enst}:{t1}-{t2}",
                    "micro_tscore": "", "is_chimeric": 1,
                    "n_reads": 0, "n_libraries": set(),
                    "spans_junction": int(junction), "biotype": biotype,
                    **study}
            rec["n_reads"] += count
            rec["n_libraries"].add(lib)
        print(f"  {Path(path).name:34} lib={lib:>3} lines={n_lines:>9,} "
              f"anchored+{n_anchored - before:>7,}", flush=True)

    # ----------------------------------------------------------------------- gates
    denom = n_absent + n_noanchor + n_anchored
    frac = n_anchored / denom if denom else 0.0
    print(f"\nGATE anchoring: {n_anchored}/{denom} target halves located in their "
          f"GENCODE v47 transcript = {frac:.4f}")
    print(f"  ENST retired since the authors' reference: {n_absent} "
          f"({n_absent / denom if denom else 0:.4f})")
    print(f"  present but target half not found:         {n_noanchor} "
          f"({n_noanchor / denom if denom else 0:.4f})")
    print("  (the stated reference spans are NOT used: only 37.5% of halves sit at the "
          "stated position in v47, so each site is re-anchored by sequence.)")
    if frac < args.gate_anchor:
        sys.exit(f"ERROR: only {frac:.3f} of target halves could be placed, below the "
                 f"{args.gate_anchor} floor. The reference or the read spans are being "
                 f"read wrongly -- do not treat a low model score on this set as a result.")

    print(f"\nreads: {n_viral:,} viral-miRNA halves, {n_host:,} host-miRNA halves")
    print(f"biotypes seen: {dict(biotypes.most_common(8))}")
    if args.mrna_only:
        print(f"  dropped {n_nonmrna:,} non-mRNA targets (3UTR/CDS is undefined there)")

    # The knockout table. In Gay's libraries KSHV miR-K12-11 is deleted in D11, so its
    # hybrids must vanish there while surviving in WT. Nothing computational can
    # substitute for this. A dataset with no knockout arm (EBV CLASH) passes --ko-groups
    # '' and the check is skipped rather than reported as a failure it cannot pass.
    if len(ko_groups) >= 2 and ko:
        wt, mut = ko_groups[-2], ko_groups[-1]
        print(f"\nΔ{args.ko_mirna} provenance check (collapsed reads per library group):")
        print(f"  {'miRNA':<24}" + "".join(f"{k:>10}" for k in ko_groups))
        for name in sorted({m for c in ko.values() for m in c},
                           key=lambda n: -sum(ko[l][n] for l in ko))[:6]:
            print(f"  {name:<24}" + "".join(f"{ko[k][name]:>10,}" for k in ko_groups))
        k11 = sum(v for n, v in ko[wt].items() if args.ko_mirna in n)
        k11d = sum(v for n, v in ko[mut].items() if args.ko_mirna in n)
        verdict = "PASS" if k11 > 10 * max(k11d, 1) else "FAIL"
        print(f"  {args.ko_mirna}: {wt}={k11:,} {mut}={k11d:,} -> {verdict}")
        if verdict == "FAIL":
            print("  FAIL means the miRNA assignment is wrong somewhere: the deleted "
                  "miRNA still has hybrids in the mutant. Stop and fix it.")
    elif not ko_groups:
        print("\nno knockout provenance check: --ko-groups is empty for this dataset")

    # ---------------------------------------------------------------------- writing
    tiers = [int(x) for x in str(args.min_reads).split(",") if x.strip()] or [1]
    for store, out in ((agg, args.out), (hostagg, args.host_out)):
        if not out:
            continue
        for r in store.values():
            r["n_libraries"] = len(r["n_libraries"])
        for k, cut_ in enumerate(tiers):
            path = Path(out) if k == 0 else Path(out).with_name(
                f"{Path(out).stem}_min{cut_}{Path(out).suffix}")
            rows = sorted((r for r in store.values() if r["n_reads"] >= cut_),
                          key=lambda r: (-r["n_reads"], r["mirna_name"]))
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=FIELDS, delimiter="\t",
                                   extrasaction="ignore")
                w.writeheader()
                w.writerows(rows)
            nj = sum(r["spans_junction"] for r in rows)
            reg = Counter(r["gene_location"] for r in rows)
            print(f"\nwrote {len(rows)} sites (>= {cut_} reads) -> {path}")
            print(f"  {len({r['mirna_id'] for r in rows})} miRNAs, "
                  f"{len({r['gene_id'] for r in rows})} genes; regions {dict(reg)}")
            print(f"  {nj} ({nj / max(len(rows), 1):.3f}) span an exon junction: their "
                  f"50-nt genomic window contains intron the read never did. Kept, "
                  f"because every other site set in this folder is cut the same way and "
                  f"panel (b) compares across them.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
