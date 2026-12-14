#!/usr/bin/env python3
"""Export the bowtie2 references the EBV CLASH reprocessing needs.

1. Spliced GENCODE v47 transcript sequences, the same sequences hyb_sites.py re-anchors
   against, so a called target half is guaranteed to be findable by the existing parser.
2. miRBase v22.1 matures, human + EBV, as DNA.
3. `enst_biotype.tsv`, ENST -> GENCODE transcript_type, which call_chimeras.py needs to
   write hyb's biotype field. Read from the GTF, since Transcripts does not keep it.

Then, outside this script (it is one command and needs ~1 h and 820 MB):

    cat transcriptome.fa mirnas.fa > combined.fa
    bowtie2-build --threads 48 combined.fa clash_idx
"""
import gzip
import re
import sys
from pathlib import Path

SRC = Path("/mnt/raid1/rafail/mreseeker_cnn/src/viral")
sys.path.insert(0, str(SRC))

from genome import Fasta                      # noqa: E402
from transcripts import Transcripts           # noqa: E402

OUT = Path("/mnt/raid1/rafail/mreseeker_cnn/data/viral/clash_ref")
OUT.mkdir(parents=True, exist_ok=True)

MATURE = Path("/mnt/raid1/rafail/mreseeker_cnn/data/viral/ref/mature.fa")


def mirnas() -> None:
    """miRBase matures for hsa + ebv, RNA -> DNA, name-tagged like hyb's DB."""
    keep, name, buf, n = [], None, [], 0
    for line in MATURE.read_text().splitlines():
        if line.startswith(">"):
            if name and buf:
                keep.append((name, "".join(buf)))
            f = line[1:].split()
            # ">hsa-miR-21-5p MIMAT0000076 Homo sapiens miR-21-5p"
            name = f"{f[0]}_{f[1]}" if len(f) > 1 else f[0]
            name = name if f[0].startswith(("hsa-", "ebv-")) else None
            buf = []
        elif name:
            buf.append(line.strip())
    if name and buf:
        keep.append((name, "".join(buf)))
    with (OUT / "mirnas.fa").open("w") as fh:
        for nm, seq in keep:
            fh.write(f">{nm}\n{seq.upper().replace('U', 'T')}\n")
            n += 1
    print(f"-> {OUT / 'mirnas.fa'}: {n} matures (hsa + ebv)", flush=True)


def transcriptome() -> None:
    tx = Transcripts()
    fa = Fasta()
    n = bp = 0
    with (OUT / "transcriptome.fa").open("w") as fh:
        for enst in list(tx.tx):
            t = tx.get(enst)
            if t is None or not t.exons:
                continue
            parts = [fa.fetch(t.chrom, lo, hi) for lo, hi in t.exons]
            seq = "".join(parts).upper()
            if t.strand == "-":
                seq = seq.translate(str.maketrans("ACGTN", "TGCAN"))[::-1]
            if len(seq) < 25:
                continue
            # hyb-style name: the parser splits on "_" and wants the ENST recoverable.
            fh.write(f">{t.gene_id}_{enst}_{t.gene_name}\n{seq}\n")
            n += 1
            bp += len(seq)
            if n % 20000 == 0:
                print(f"   {n:,} transcripts, {bp / 1e6:.0f} Mb", flush=True)
    print(f"-> {OUT / 'transcriptome.fa'}: {n:,} transcripts, {bp / 1e6:.0f} Mb",
          flush=True)


def biotypes() -> None:
    """ENST -> transcript_type, straight from the GTF. Transcripts does not retain it."""
    from transcripts import GTF                                      # noqa: PLC0415
    opener = gzip.open if str(GTF).endswith(".gz") else open
    n = 0
    with opener(GTF, "rt") as fh, (OUT / "enst_biotype.tsv").open("w") as out:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.split("\t")
            if len(f) < 9 or f[2] != "transcript":
                continue
            m_id = re.search(r'transcript_id "([^".]+)', f[8])
            m_ty = re.search(r'transcript_type "([^"]+)', f[8])
            if m_id and m_ty:
                out.write(f"{m_id.group(1)}\t{m_ty.group(1)}\n")
                n += 1
    print(f"-> {OUT / 'enst_biotype.tsv'}: {n:,} transcripts", flush=True)


if __name__ == "__main__":
    mirnas()
    transcriptome()
    biotypes()
