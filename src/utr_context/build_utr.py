"""Build one 3'UTR per protein-coding gene and place every evaluation row inside it.

    python3 src/utr_context/build_utr.py

Transcript per gene: MANE_Select, else Ensembl_canonical (protein_coding transcripts only).
3'UTR = the UTR exon blocks 3' of the CDS, stop codon trimmed off (GENCODE UTR features include it),
spliced, in mRNA sense.

A row is placed when the centre of its 50-nt window falls in a 3'UTR block of a gene on the same strand
(MANE wins over canonical-only, then the longer UTR). w0 = 0-based start of the window in the spliced
UTR; `match` says whether utr[w0:w0+50] equals the row's `gene` (False for windows that cross a UTR
boundary or an exon junction; those keep w0 from the centre).

Writes data/utr_context/:
  utr3.tsv.gz              tid gene_name chr strand mane utr_len blocks seq
  map/<set>.tsv.gz         row tid w0 match         (one line per input row; tid empty = not in a 3'UTR)
"""
import gzip
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DATA, FIT_SET, GENOME, GTF, OCC, STRATA, TEST_SETS, TRAIN_SET, WIN,  # noqa: E402
                    dna, rc)

ATTR = re.compile(r'(\S+) "([^"]*)"')


def parse_gtf():
    tx = {}                                   # tid -> dict
    cds_lo, cds_hi = defaultdict(lambda: 10 ** 12), defaultdict(int)      # CDS only
    stop_lo, stop_hi = defaultdict(lambda: 10 ** 12), defaultdict(int)
    utr = defaultdict(list)
    with gzip.open(GTF, "rt") as fh:
        for line in fh:
            if line[0] == "#" or ("MANE_Select" not in line and "Ensembl_canonical" not in line):
                continue
            f = line.rstrip("\n").split("\t")
            if f[2] not in ("UTR", "CDS", "stop_codon", "transcript"):
                continue
            a = f[8]
            if 'transcript_type "protein_coding"' not in a:
                continue
            tid = a.split('transcript_id "', 1)[1].split('"', 1)[0]
            s, e = int(f[3]), int(f[4])
            if f[2] == "transcript":
                kv = ATTR.findall(a)
                tags = {v for k, v in kv if k == "tag"}
                d = dict(kv)
                tx[tid] = {"tid": tid, "gene_id": d["gene_id"], "gene_name": d.get("gene_name", ""),
                           "chr": "MT" if f[0] == "chrM" else f[0].replace("chr", ""),
                           "strand": f[6], "mane": "MANE_Select" in tags}
            elif f[2] == "CDS":
                cds_lo[tid] = min(cds_lo[tid], s); cds_hi[tid] = max(cds_hi[tid], e)
            elif f[2] == "stop_codon":
                stop_lo[tid] = min(stop_lo[tid], s); stop_hi[tid] = max(stop_hi[tid], e)
            else:
                utr[tid].append((s, e))
    rows = []
    for tid, t in tx.items():
        if tid not in cds_hi:
            continue
        # GENCODE UTR features include the stop codon: take UTR blocks 3' of the CDS, then trim it off
        if t["strand"] == "+":
            hi = max(cds_hi[tid], stop_hi[tid])
            b = sorted((max(s, hi + 1), e) for s, e in utr[tid] if s > cds_hi[tid] and e > hi)
        else:
            lo = min(cds_lo[tid], stop_lo[tid])
            b = sorted(((s, min(e, lo - 1)) for s, e in utr[tid] if e < cds_lo[tid] and s < lo),
                       reverse=True)                                       # mRNA order
        if b:
            rows.append({**t, "blocks": b, "utr_len": sum(e - s + 1 for s, e in b)})
    df = pd.DataFrame(rows)
    # one transcript per gene: MANE first, then longest UTR
    df = df.sort_values(["gene_id", "mane", "utr_len"], ascending=[True, False, False]).drop_duplicates("gene_id")
    return df.reset_index(drop=True)


def fetch(regions):
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
        fh.write("\n".join(dict.fromkeys(regions)) + "\n")
    out = subprocess.run(["samtools", "faidx", GENOME, "-r", fh.name], capture_output=True, text=True,
                         check=True).stdout
    os.unlink(fh.name)
    seqs, cur = {}, None
    for line in out.splitlines():
        if line.startswith(">"):
            cur = line[1:]; seqs[cur] = []
        else:
            seqs[cur].append(line)
    return {k: "".join(v).upper() for k, v in seqs.items()}


def add_seqs(df):
    reg = [f"{c}:{s}-{e}" for c, b in zip(df.chr, df.blocks) for s, e in b]
    S = fetch(reg)
    seqs = []
    for c, sd, b in zip(df.chr, df.strand, df.blocks):
        parts = [S[f"{c}:{s}-{e}"] for s, e in b]
        seqs.append("".join(rc(p) for p in parts) if sd == "-" else "".join(parts))
    df["seq"] = seqs
    return df


def block_table(df):
    """one line per UTR block with its spliced offset (mRNA sense)"""
    out = []
    for i, (c, sd, b, mane, L) in enumerate(zip(df.chr, df.strand, df.blocks, df.mane, df.utr_len)):
        off = 0
        for s, e in b:
            out.append((c, sd, s, e, off, i, mane, L))
            off += e - s + 1
    return pd.DataFrame(out, columns=["chr", "strand", "s", "e", "off", "ti", "mane", "L"])


def place(d, utr, B):
    """d: chr start end strand gene (1-based inclusive window). Returns tid, w0, match per row."""
    n = len(d)
    tid = np.full(n, "", dtype=object); w0 = np.full(n, -1, int); match = np.zeros(n, bool)
    ok = d[["chr", "start", "end", "strand"]].notna().all(axis=1).to_numpy() & d.strand.isin(["+", "-"]).to_numpy()
    chrs = d.chr.astype(str).str.replace("^chr", "", regex=True).replace({"M": "MT"}).to_numpy()
    st = pd.to_numeric(d.start, errors="coerce").fillna(-1).astype(int).to_numpy()
    en = pd.to_numeric(d.end, errors="coerce").fillna(-1).astype(int).to_numpy()
    sd = d.strand.astype(str).to_numpy()
    gene = d.gene.map(dna).to_numpy()
    # centre nt = window index 24 in mRNA sense
    cen = np.where(sd == "+", st + 24, en - 24)
    for (c, s_), g in B.groupby(["chr", "strand"]):
        idx = np.where(ok & (chrs == c) & (sd == s_))[0]
        if not len(idx):
            continue
        g = g.sort_values("s")
        gs, ge = g.s.to_numpy(), g.e.to_numpy()
        maxe = np.maximum.accumulate(ge)
        rank = (g.mane.to_numpy().astype(int) * 10 ** 7 + g.L.to_numpy())
        for i in idx:
            x = cen[i]
            k = np.searchsorted(gs, x, side="right")          # blocks with s <= x are [0, k)
            best, br = -1, -1
            j = k - 1
            while j >= 0 and maxe[j] >= x:
                if ge[j] >= x and rank[j] > br:
                    best, br = j, rank[j]
                j -= 1
            if best < 0:
                continue
            row = g.iloc[best]
            pc = row.off + (x - row.s if s_ == "+" else row.e - x)   # spliced position of the centre
            t = utr.seq.iat[row.ti]
            tid[i] = utr.tid.iat[row.ti]; w0[i] = pc - 24
            match[i] = t[max(0, pc - 24):pc - 24 + WIN] == gene[i]
    return tid, w0, match


def main():
    os.makedirs(f"{DATA}/map", exist_ok=True)
    f_utr = f"{DATA}/utr3.tsv.gz"
    if os.path.exists(f_utr):
        utr = pd.read_csv(f_utr, sep="\t")
        utr["blocks"] = utr.blocks.map(lambda s: [tuple(map(int, x.split("-"))) for x in s.split(",")])
    else:
        utr = add_seqs(parse_gtf())
        o = utr.copy(); o["blocks"] = o.blocks.map(lambda b: ",".join(f"{s}-{e}" for s, e in b))
        o[["tid", "gene_name", "chr", "strand", "mane", "utr_len", "blocks", "seq"]].to_csv(f_utr, sep="\t",
                                                                                           index=False)
    print(f"3'UTRs: {len(utr)} genes ({utr.mane.sum()} MANE), median length {int(utr.utr_len.median())} nt",
          flush=True)
    B = block_table(utr)

    for s in [TRAIN_SET, FIT_SET] + TEST_SETS:
        d = pd.read_csv(f"{STRATA}/{s}.tsv.gz", sep="\t", usecols=["gene", "chr", "start", "end", "strand"],
                        low_memory=False)
        tid, w0, m = place(d, utr, B)
        pd.DataFrame({"row": np.arange(len(d)), "tid": tid, "w0": w0, "match": m}).to_csv(
            f"{DATA}/map/{s}.tsv.gz", sep="\t", index=False)
        print(f"{s}: {len(d)} rows, {np.mean(tid != ''):.1%} in a 3'UTR, {m.mean() / max(np.mean(tid != ''), 1e-9):.1%}"
              f" of those sequence-matched", flush=True)

    o = pd.read_csv(OCC, sep="\t", usecols=["site_id", "gene"])
    p = o.site_id.str.extract(r"^(\w+):(\d+)-(\d+):([+-])$")
    d = pd.DataFrame({"chr": p[0], "start": p[1].astype(float), "end": p[2].astype(float), "strand": p[3],
                      "gene": o.gene})
    tid, w0, m = place(d, utr, B)
    pd.DataFrame({"row": np.arange(len(d)), "tid": tid, "w0": w0, "match": m}).to_csv(
        f"{DATA}/map/occupancy.tsv.gz", sep="\t", index=False)
    print(f"occupancy: {len(d)} rows, {np.mean(tid != ''):.1%} in a 3'UTR, {m.mean() / max(np.mean(tid != ''), 1e-9):.1%}"
          f" of those sequence-matched", flush=True)


if __name__ == "__main__":
    main()
