#!/usr/bin/env python3
"""bowtie2 --local SAM -> a .hyb table in the format src/viral/hyb_sites.py already reads.

This stands in for hyb's `detect` step. hyb itself is not in bioconda and its `analyse`
step needs licence-gated UNAFold, but the only thing this benchmark wants from it is the
chimera call: which two references the two halves of one read came from, and where in the
read each half sits. hyb_sites.py re-anchors the target half by searching the transcript
for the read's own sequence, so the reference coordinate here is only a tie-break hint and
does not have to be exact.

A read is a chimera when its best miRNA alignment and its best transcript alignment cover
two near-disjoint stretches of the same read. Both halves must be on the forward strand:
the chimeric read holds the miRNA sense and the mRNA sense, so an antisense transcript hit
is a different event and is counted separately rather than used.

Output is the 15-field hyb line: id_count, read, energy, then per half name, span in the
read, span in the reference, e-value. Spans are 1-based inclusive, as hyb writes them.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter

MIR_RE = re.compile(r"^(?:hsa|ebv)-.*_MIMAT[0-9]+$")
TX_RE = re.compile(r"^(ENSG[0-9]+)(?:\.[0-9]+)?_(ENST[0-9]+)(?:\.[0-9]+)?_(.+)$")
CIG_RE = re.compile(r"(\d+)([MIDNSHP=X])")

# GENCODE transcript_type -> hyb's own biotype vocabulary. hyb_sites.MRNA_BIOTYPES is
# {"mRNA", "pr-tr"}, and TARGET_RE's last group allows only [A-Za-z0-9-], so every other
# label is passed through with "_" turned into "-".
BIOTYPE = {"protein_coding": "mRNA", "processed_transcript": "pr-tr"}


def read_span(cigar: str, flag: int, rlen: int) -> tuple[int, int, int]:
    """(1-based start, end in the ORIGINAL read, aligned length) for a local alignment."""
    ops = CIG_RE.findall(cigar)
    lead = int(ops[0][0]) if ops and ops[0][1] in "SH" else 0
    tail = int(ops[-1][0]) if len(ops) > 1 and ops[-1][1] in "SH" else 0
    qlen = sum(int(n) for n, o in ops if o in "MIS=X")        # read bases in SEQ
    aln = qlen - lead - tail
    s, e = lead + 1, lead + aln
    if flag & 16:                      # SEQ is reverse-complemented; flip to read order
        s, e = rlen - e + 1, rlen - s + 1
    return s, e, aln


def ref_end(pos: int, cigar: str) -> int:
    span = sum(int(n) for n, o in CIG_RE.findall(cigar) if o in "MDN=X")
    return pos + span - 1


def biotype_of(enst: str, bt: dict[str, str]) -> str:
    g = bt.get(enst, "unknown")
    return BIOTYPE.get(g, g.replace("_", "-"))


def best_pair(alns: list[tuple], min_half: int, max_overlap: int, min_cov: float,
              rlen: int, stats: Counter):
    """Highest-scoring (miRNA, transcript) pair covering two near-disjoint read halves."""
    mirs = [a for a in alns if a[0] == "mir"]
    txs = [a for a in alns if a[0] == "tx"]
    if not mirs:
        stats["no_mirna_half"] += 1
        return None
    if not txs:
        stats["no_target_half"] += 1
        return None
    best = None
    for m in mirs:
        for t in txs:
            if m[5] < min_half or t[5] < min_half:
                continue
            lo_e, hi_s = min(m[4], t[4]), max(m[3], t[3])
            overlap = max(0, lo_e - hi_s + 1)
            if overlap > max_overlap:
                continue
            cov = (m[5] + t[5] - overlap) / rlen
            if cov < min_cov:
                continue
            score = m[6] + t[6]
            if best is None or score > best[0]:
                best = (score, m, t)
    if best is None:
        stats["halves_not_disjoint"] += 1
        return None
    return best[1], best[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--biotypes", required=True, help="ENST<TAB>transcript_type")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-half", type=int, default=17)
    ap.add_argument("--max-overlap", type=int, default=4)
    ap.add_argument("--min-cov", type=float, default=0.60)
    a = ap.parse_args()

    bt = {}
    with open(a.biotypes) as fh:
        for line in fh:
            k, _, v = line.rstrip("\n").partition("\t")
            bt[k] = v

    stats = Counter()
    out = open(a.out, "w")
    cur = None
    alns: list[tuple] = []
    seq = ""
    rlen = 0

    def flush():
        nonlocal alns, seq, rlen
        if cur is None or not alns:
            return
        stats["reads_with_alignments"] += 1
        pair = best_pair(alns, a.min_half, a.max_overlap, a.min_cov, rlen, stats)
        if pair is None:
            return
        m, t = pair
        mm = TX_RE.match(t[1])
        gene_id, enst, sym = mm.groups()
        tname = f"{gene_id}_{enst}_{sym}_{biotype_of(enst, bt)}"
        stats["chimeras"] += 1
        stats["chimeras_ebv" if t and m[1].startswith("ebv-") else "chimeras_hsa"] += 1
        out.write("\t".join([
            cur, seq, ".",
            m[1], str(m[3]), str(m[4]), str(m[7]), str(m[8]), "0.001",
            tname, str(t[3]), str(t[4]), str(t[7]), str(t[8]), "0.001"]) + "\n")

    for line in sys.stdin:
        if line.startswith("@"):
            continue
        f = line.rstrip("\n").split("\t")
        if len(f) < 11:
            continue
        qname, flag, rname, pos, cigar, sq = f[0], int(f[1]), f[2], f[3], f[5], f[9]
        if qname != cur:
            flush()
            cur, alns, seq, rlen = qname, [], "", 0
            stats["reads"] += 1
        if flag & 4 or rname == "*":
            continue
        if not seq and sq != "*":
            seq = sq if not flag & 16 else sq.translate(
                str.maketrans("ACGTN", "TGCAN"))[::-1]
            rlen = len(seq)
        if not rlen:
            continue
        if flag & 16:
            stats["antisense_hits"] += 1
            continue                       # chimera carries miRNA and mRNA sense
        kind = "mir" if MIR_RE.match(rname) else ("tx" if TX_RE.match(rname) else None)
        if kind is None:
            continue
        p = int(pos)
        s, e, aln = read_span(cigar, flag, rlen)
        score = 0
        for tag in f[11:]:
            if tag.startswith("AS:i:"):
                score = int(tag[5:])
                break
        alns.append((kind, rname, p, s, e, aln, score, p, ref_end(p, cigar)))
    flush()
    out.close()

    for k in ["reads", "reads_with_alignments", "antisense_hits", "no_mirna_half",
              "no_target_half", "halves_not_disjoint", "chimeras", "chimeras_ebv",
              "chimeras_hsa"]:
        print(f"{k:24} {stats[k]:,}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
