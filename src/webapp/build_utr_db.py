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

Scan space: ``--region utr3`` (default) packs the 3'UTR alone, as it always has.
``--region transcript`` packs the whole spliced mRNA -- 5'UTR + CDS + 3'UTR -- and records
the CDS boundary per transcript so the client can label each window's region. That is a
wider net than the convention: TargetScan and DIANA-microT both report against one
representative 3'UTR per gene. It is defensible here because the repo's own evaluation
already measures the model inside coding sequence, where most of the observed sites are:
``results/viral_evaluation.csv`` stratum ``region_CDS`` carries 7,594 of KSHV's 10,877
positives and 19,925 of EBV SNU719's 37,571, at twin AUC 0.803 and 0.794 against 0.852 in
the 3'UTR -- a few points lower, and still far above TargetScanCnn's 0.668 and 0.635.
**5'UTR windows are not characterised at all**: no stratum covers them, so a client that
scans the whole mRNA must say so rather than imply the same footing.
The gene locus is deliberately not offered. Introns are spliced out before AGO2 reaches
the message, and packing them would cost 284.6 MB against 17.6 for the mRNA.

Output (to ``--out``, default ``docs/data`` -- GitHub Pages serves ``docs/`` at the repo
root, so the built site lives there rather than under ``src/``). The two regions write
different names on purpose, so both datasets can sit side by side and a transcript build
cannot silently replace the 3'UTR data a deployed page already points at.

* ``utr3.bin``     -- 2-bit packed (A=0 C=1 G=2 T=3), all 3'UTRs concatenated, 4 nt/byte.
* ``utr3.b64.txt`` -- the same bytes, base64, for hosts that serve no ``.bin`` extension
                      (the claude.ai artifact host is one). Costs 33% in transfer
                      (8.5 -> 11.3 MB) and one chunked ``atob`` on load. GitHub Pages
                      serves ``utr3.bin`` directly, and ``scan-worker.js`` prefers it;
                      this file is the fallback, and is not tracked in git.
* ``genes.json``   -- parallel arrays: symbol, ENSG, ENST, nt offset, nt length, chrom,
                      strand, and the N-exception runs (2-bit cannot encode N; the few
                      ambiguous bases are listed and restored as N on the client, which
                      maps them to the model's pad index exactly as training did). Also
                      ``region`` and ``blob``, naming what was packed and which file holds
                      it, so the client reads the layout rather than assuming it.
* ``tx.bin`` / ``tx.b64.txt`` / ``transcripts.json``
                      -- the ``--region transcript`` equivalents. The index carries the
                      same arrays plus ``cds_start`` and ``cds_end``, 0-based half-open
                      into the spliced mRNA, so the three regions are ``[0, cds_start)``,
                      ``[cds_start, cds_end)`` and ``[cds_end, length)``.
* ``mirnas.json``  -- miRBase mature name -> sequence, from the repo's own table.

Both JSONs are also written ``.gz``; serve whichever the host supports.

    python3 src/webapp/build_utr_db.py                        # 3'UTR, as before
    python3 src/webapp/build_utr_db.py --region transcript    # whole spliced mRNA
                                                  # both need GENCODE_GTF + HG38 on disk

Verification: every packed sequence is unpacked again and compared byte-for-byte with
the sequence cut from the genome, and the script aborts on the first mismatch. A silent
strand or offset error here would be invisible in the app -- it would just score the
wrong sequence confidently -- so the check is not optional. In transcript mode the CDS
boundary gets its own pass, checked against the independently derived ``utr3_seq`` rather
than against itself: the packed mRNA from ``cds_end`` on must equal the 3'UTR base for
base, or the build fails. A boundary off by one would mislabel the region of every window
downstream of it.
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


def transcript_seq(t, fa: Fasta) -> str:
    """The whole spliced mRNA of *t*, 5'->3': 5'UTR + CDS + 3'UTR, introns removed.

    ``t.exons`` is already in transcript order after ``finalise()``, so this is the same
    concatenation ``Transcript.spliced`` performs window by window -- the sequence AGO2
    actually sees, which is why the gene locus is not an option here: an intron is spliced
    out before the complex ever reaches the message.
    """
    parts = [fa.fetch(t.chrom, lo, hi) if t.strand == "+"
             else revcomp(fa.fetch(t.chrom, lo, hi)) for lo, hi in t.exons]
    return "".join(parts).upper()


def cds_bounds(t) -> tuple[int, int]:
    """CDS extent as a 0-based half-open span of **transcript** coordinates.

    ``cds_lo``/``cds_hi`` bound the CDS genomically, so which end is the start codon
    depends on the strand. Returned as ``[start, end)`` into the spliced mRNA, which makes
    the three regions a client can label simply ``[0, start)``, ``[start, end)`` and
    ``[end, length)``.
    """
    g_start = t.cds_lo if t.strand == "+" else t.cds_hi - 1
    g_end = t.cds_hi - 1 if t.strand == "+" else t.cds_lo
    a, b = t.to_transcript(g_start), t.to_transcript(g_end)
    if a is None or b is None:
        raise ValueError("CDS bound falls outside the exons")
    return a - 1, b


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
    ap.add_argument("--region", choices=("utr3", "transcript"), default="utr3",
                    help="What to pack per transcript. utr3 (default): the 3'UTR only, "
                         "written as utr3.bin + genes.json -- the historical output, same "
                         "sequence and same arrays as before (genes.json gains only the two "
                         "descriptive keys region and blob). transcript: the whole spliced mRNA, written as "
                         "tx.bin + transcripts.json with CDS boundaries, so the client can "
                         "scan and label 5'UTR / CDS / 3'UTR. The two sets of files have "
                         "different names on purpose: a transcript build must not silently "
                         "replace the 3'UTR data a deployed page is already pointing at.")
    a = ap.parse_args()
    whole = a.region == "transcript"
    # Names kept apart so both datasets can sit in docs/data at once.
    blob_stem = "tx" if whole else "utr3"
    index_name = "transcripts.json" if whole else "genes.json"

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    print("reading MANE Select tags ...", flush=True)
    mane = mane_select(a.gtf)
    print(f"  {len(mane)} MANE Select transcripts")

    print("indexing transcripts (cached pickle after the first run) ...", flush=True)
    tx = Transcripts(a.gtf)
    fa = Fasta(a.genome) if a.genome else Fasta()

    sym, ensg, enst, off, ln, chrom, strand = [], [], [], [], [], [], []
    cds_start, cds_end = [], []
    nruns: dict[str, list[list[int]]] = {}
    blob = bytearray()
    n_nt = 0
    skipped_short = skipped_nocds = skipped_cds = 0

    for tid in sorted(mane):
        t = tx.tx.get(tid)
        if t is None or t.cds_lo is None:
            skipped_nocds += 1
            continue
        seq = transcript_seq(t, fa) if whole else utr3_seq(t, fa)
        if len(seq) < WIN:
            skipped_short += 1
            continue
        if whole:
            # A transcript whose CDS cannot be placed in spliced space is dropped rather
            # than packed with a guessed boundary: an off-by-one here would mislabel every
            # window's region, which is worse than the gene being absent.
            try:
                c0, c1 = cds_bounds(t)
            except ValueError:
                skipped_cds += 1
                continue
            want_utr3 = sum(hi - lo for lo, hi in t.utr3())
            if not (0 <= c0 < c1 <= len(seq)) or len(seq) - c1 != want_utr3:
                skipped_cds += 1
                continue
            cds_start.append(c0)
            cds_end.append(c1)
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

    what = "mRNA" if whole else "UTR"
    print(f"  kept {len(sym)} genes, {n_nt} nt, blob {len(blob)/1e6:.2f} MB "
          f"(skipped: {skipped_short} {what}<{WIN}nt, {skipped_nocds} no CDS/absent"
          + (f", {skipped_cds} CDS unplaceable" if whole else "") + ")")
    print(f"  {len(nruns)} genes carry non-ACGT bases")

    print("verifying every packed sequence against the genome ...", flush=True)
    bad = 0
    for i, tid in enumerate(enst):
        t = tx.tx[tid]
        want = transcript_seq(t, fa) if whole else utr3_seq(t, fa)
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

    if whole:
        # The region labels are only worth shipping if the boundary is right, so check it
        # against the independently derived 3'UTR rather than against itself: the tail of
        # the packed mRNA from cds_end on must BE utr3_seq, base for base.
        print("verifying CDS boundaries against utr3_seq ...", flush=True)
        badc = 0
        for i, tid in enumerate(enst):
            t = tx.tx[tid]
            tail = transcript_seq(t, fa)[cds_end[i]:]
            if tail != utr3_seq(t, fa):
                badc += 1
                if badc <= 3:
                    print(f"  CDS MISMATCH {tid} ({t.gene_name})")
            if i % 4000 == 0:
                print(f"  {i}/{len(enst)}", flush=True)
        if badc:
            print(f"FAILED: {badc} CDS boundaries disagree with utr3_seq", file=sys.stderr)
            return 1
        print(f"  OK: all {len(enst)} CDS boundaries place the 3'UTR exactly")

    (out / f"{blob_stem}.bin").write_bytes(bytes(blob))
    # Published form: see the module docstring on why base64 rather than the raw bytes.
    (out / f"{blob_stem}.b64.txt").write_text(base64.b64encode(bytes(blob)).decode("ascii"))

    genes = {"win": WIN, "assembly": "hg38", "annotation": Path(a.gtf).name,
             "transcript_set": "MANE Select", "region": a.region, "blob": f"{blob_stem}.bin",
             "symbol": sym, "ensg": ensg, "enst": enst,
             "offset": off, "length": ln, "chrom": chrom, "strand": strand,
             "n_runs": nruns}
    if whole:
        # 0-based half-open into the spliced mRNA: 5'UTR = [0, cds_start),
        # CDS = [cds_start, cds_end), 3'UTR = [cds_end, length).
        genes["cds_start"] = cds_start
        genes["cds_end"] = cds_end
    _write_json(out / index_name, genes)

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
