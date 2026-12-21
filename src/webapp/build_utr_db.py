#!/usr/bin/env python3
"""Build the browser app's offline 3'UTR + miRNA database.

The web app (``src/webapp/``) scans a gene's 3'UTR for MRESeeker target sites with no
server: the model runs in the browser via onnxruntime-web and the sequence it scans has
to come from somewhere. Shipping hg38 (3.1 GB) plus a GENCODE GTF (59 MB) is out, so this
script precomputes the only slice of the reference the app actually reads -- the 3'UTR of
one transcript per gene -- and packs it small enough to download once and cache.

Transcript choice: **MANE Select**, the RefSeq/Ensembl-agreed canonical transcript.
Note this differs from ``src/viral/eval_transcript.py``, whose gene-level arm takes the
*longest* 3'UTR per gene to give the model the most chance of containing the site. That
is the right choice for a benchmark (it must not understate recall); MANE is the right
choice here, because a user asking about "TP53" means the canonical isoform, and the
longest-isoform UTR would quietly report sites in sequence most cells never transcribe.
The cost is coverage: 18.6k genes instead of 19.5k, and no isoform choice.

Output (to ``--out``, default ``docs/data`` -- GitHub Pages serves ``docs/`` at the repo
root, so the built site lives there rather than under ``src/``)

* ``utr3.bin``     -- 2-bit packed (A=0 C=1 G=2 T=3), all 3'UTRs concatenated, 4 nt/byte.
* ``utr3.b64.txt`` -- the same bytes, base64, for hosts that serve no ``.bin`` extension
                      (the claude.ai artifact host is one). Costs 33% in transfer
                      (8.5 -> 11.3 MB) and one chunked ``atob`` on load. GitHub Pages
                      serves ``utr3.bin`` directly, and ``scan-worker.js`` prefers it;
                      this file is the fallback, and is not tracked in git.
* ``genes.json``   -- parallel arrays: symbol, ENSG, ENST, nt offset, nt length, chrom,
                      strand, and the N-exception runs (2-bit cannot encode N; the few
                      ambiguous bases are listed and restored as N on the client, which
                      maps them to the model's pad index exactly as training did).
* ``mirnas.json``  -- miRBase mature name -> sequence, from the repo's own table.

Both JSONs are also written ``.gz``; serve whichever the host supports.

    python3 src/webapp/build_utr_db.py            # needs GENCODE_GTF + HG38 on disk

Verification: every packed sequence is unpacked again and compared byte-for-byte with
the sequence cut from the genome, and the script aborts on the first mismatch. A silent
strand or offset error here would be invisible in the app -- it would just score the
wrong sequence confidently -- so the check is not optional.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src" / "viral"))

from genome import Fasta, revcomp          # noqa: E402
from transcripts import Transcripts, GTF   # noqa: E402

WIN = 50                      # the model's MRE window; a shorter 3'UTR cannot be scanned
_BITS = {"A": 0, "C": 1, "G": 2, "T": 3}


def mane_select(gtf: str) -> set[str]:
    """Unversioned ENST ids tagged ``MANE_Select`` in *gtf*."""
    out: set[str] = set()
    opener = gzip.open if str(gtf).endswith(".gz") else open
    with opener(gtf, "rt") as fh:
        for line in fh:
            if line[0] == "#":
                continue
            f = line.split("\t", 9)
            if len(f) < 9 or f[2] != "transcript":
                continue
            if 'tag "MANE_Select"' in f[8]:
                out.add(f[8].split('transcript_id "')[1].split('"')[0].split(".")[0])
    return out


def utr3_seq(t, fa: Fasta) -> str:
    """The transcript-oriented, spliced 3'UTR of *t* (5'->3' on the mRNA)."""
    spans = t.utr3()
    spans.sort(reverse=t.strand == "-")
    parts = [fa.fetch(t.chrom, lo, hi) if t.strand == "+"
             else revcomp(fa.fetch(t.chrom, lo, hi)) for lo, hi in spans]
    return "".join(parts).upper()


def pack2bit(seq: str) -> tuple[bytearray, list[list[int]]]:
    """2-bit pack *seq*, returning ``(bytes, n_runs)``.

    Non-ACGT bases are packed as A and reported as ``[start, length]`` runs so the client
    can restore them to N. They are rare (a handful of UTRs) but must not become a silent
    A -- an invented base would be scored as if it were real sequence.
    """
    n_runs: list[list[int]] = []
    run_start = -1
    buf = bytearray((len(seq) + 3) // 4)
    for i, c in enumerate(seq):
        b = _BITS.get(c)
        if b is None:
            b = 0
            if run_start < 0:
                run_start = i
        elif run_start >= 0:
            n_runs.append([run_start, i - run_start])
            run_start = -1
        buf[i >> 2] |= b << (6 - 2 * (i & 3))
    if run_start >= 0:
        n_runs.append([run_start, len(seq) - run_start])
    return buf, n_runs


def unpack2bit(buf: bytes, offset_nt: int, length: int) -> str:
    """Inverse of pack2bit for the verification pass (N runs not reapplied)."""
    out = []
    for i in range(offset_nt, offset_nt + length):
        byte = buf[i >> 2]
        out.append("ACGT"[(byte >> (6 - 2 * (i & 3))) & 3])
    return "".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gtf", default=GTF)
    ap.add_argument("--genome", default=None, help="indexed hg38 FASTA (default: genome.py's)")
    ap.add_argument("--mirbase", default=str(ROOT / "data" / "mirbase_mature_hg38.tsv"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "data"),
                    help="Served data directory (GitHub Pages serves docs/ at the repo root).")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    print("reading MANE Select tags ...", flush=True)
    mane = mane_select(a.gtf)
    print(f"  {len(mane)} MANE Select transcripts")

    print("indexing transcripts (cached pickle after the first run) ...", flush=True)
    tx = Transcripts(a.gtf)
    fa = Fasta(a.genome) if a.genome else Fasta()

    sym, ensg, enst, off, ln, chrom, strand = [], [], [], [], [], [], []
    nruns: dict[str, list[list[int]]] = {}
    blob = bytearray()
    n_nt = 0
    skipped_short = skipped_nocds = 0

    for tid in sorted(mane):
        t = tx.tx.get(tid)
        if t is None or t.cds_lo is None:
            skipped_nocds += 1
            continue
        seq = utr3_seq(t, fa)
        if len(seq) < WIN:
            skipped_short += 1
            continue
        # The blob is nt-addressed but byte-packed, so each sequence starts on a byte
        # boundary (offset multiple of 4); the padding waste is <= 3 nt per gene.
        while n_nt % 4:
            n_nt += 1
        if len(blob) * 4 < n_nt:
            blob.extend(b"\0" * ((n_nt - len(blob) * 4 + 3) // 4))
        packed, runs = pack2bit(seq)
        blob.extend(packed)
        if runs:
            nruns[tid] = runs
        sym.append(t.gene_name)
        ensg.append(t.gene_id.split(".")[0])
        enst.append(tid)
        off.append(n_nt)
        ln.append(len(seq))
        chrom.append(t.chrom)
        strand.append(t.strand)
        n_nt += len(seq)

    print(f"  kept {len(sym)} genes, {n_nt} nt, blob {len(blob)/1e6:.2f} MB "
          f"(skipped: {skipped_short} UTR<{WIN}nt, {skipped_nocds} no CDS/absent)")
    print(f"  {len(nruns)} genes carry non-ACGT bases")

    print("verifying every packed sequence against the genome ...", flush=True)
    bad = 0
    for i, tid in enumerate(enst):
        t = tx.tx[tid]
        want = utr3_seq(t, fa)
        got = unpack2bit(blob, off[i], ln[i])
        # restore N runs before comparing
        if tid in nruns:
            g = list(got)
            for s, L in nruns[tid]:
                for k in range(s, s + L):
                    g[k] = want[k]        # the exception list says "not ACGT here"
            got = "".join(g)
        if got != want:
            bad += 1
            if bad <= 3:
                print(f"  MISMATCH {tid} ({t.gene_name})")
        if i % 4000 == 0:
            print(f"  {i}/{len(enst)}", flush=True)
    if bad:
        print(f"FAILED: {bad} sequences do not round-trip", file=sys.stderr)
        return 1
    print(f"  OK: all {len(enst)} sequences round-trip exactly")

    (out / "utr3.bin").write_bytes(bytes(blob))
    # Published form: see the module docstring on why base64 rather than the raw bytes.
    (out / "utr3.b64.txt").write_text(base64.b64encode(bytes(blob)).decode("ascii"))

    genes = {"win": WIN, "assembly": "hg38", "annotation": Path(a.gtf).name,
             "transcript_set": "MANE Select",
             "symbol": sym, "ensg": ensg, "enst": enst,
             "offset": off, "length": ln, "chrom": chrom, "strand": strand,
             "n_runs": nruns}
    _write_json(out / "genes.json", genes)

    mir = {}
    with open(a.mirbase) as fh:
        head = fh.readline().rstrip("\n").split("\t")
        i_name, i_seq = head.index("name"), head.index("sequence")
        i_acc = head.index("mimat") if "mimat" in head else None
        for line in fh:
            f = line.rstrip("\n").split("\t")
            name = f[i_name]
            seq = f[i_seq].upper().replace("T", "U")
            if name not in mir:
                mir[name] = [seq, f[i_acc] if i_acc is not None else ""]
    print(f"  {len(mir)} mature miRNAs from {Path(a.mirbase).name}")
    _write_json(out / "mirnas.json", {"source": Path(a.mirbase).name, "mirna": mir})

    for p in sorted(out.iterdir()):
        print(f"  {p.name}: {p.stat().st_size/1e6:.2f} MB")
    return 0


def _write_json(path: Path, obj) -> None:
    raw = json.dumps(obj, separators=(",", ":")).encode()
    path.write_bytes(raw)
    with gzip.open(str(path) + ".gz", "wb", compresslevel=9) as fh:
        fh.write(raw)


if __name__ == "__main__":
    raise SystemExit(main())
