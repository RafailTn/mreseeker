"""Random access to an indexed FASTA, using only the standard library.

`samtools faidx` writes a five-column index (name, length, offset, line bases,
line width) that is enough to seek straight to any interval, so src/viral/ does
not need pysam or pyfaidx in the pixi env.
"""
from __future__ import annotations

import os
from pathlib import Path

DEFAULT_HG38 = os.environ.get(
    "MRESEEKER_HG38", "/mnt/raid1/rafail/aluaca/ref/GRCh38.primary_assembly.genome.fa")

RCT = str.maketrans("ACGTNacgtn", "TGCANtgcan")


class Fasta:
    def __init__(self, path: str | Path = DEFAULT_HG38):
        self.path = Path(path)
        fai = Path(str(self.path) + ".fai")
        if not self.path.exists() or not fai.exists():
            raise FileNotFoundError(
                f"{self.path} (+ .fai) not found -- run `bash src/viral/fetch_data.sh`")
        self.idx = {}
        for line in fai.read_text().splitlines():
            name, length, offset, lbases, lwidth = line.split("\t")[:5]
            self.idx[name] = (int(length), int(offset), int(lbases), int(lwidth))
        self._fh = open(self.path, "rb")

    def __contains__(self, chrom: str) -> bool:
        return chrom in self.idx

    def fetch(self, chrom: str, start: int, end: int) -> str:
        """Sequence of ``[start, end)``, 0-based half-open, upper-case.

        Out-of-range requests are clipped, so the caller must check the length.
        """
        if chrom not in self.idx:
            return ""
        length, offset, lbases, lwidth = self.idx[chrom]
        start, end = max(0, start), min(length, end)
        if end <= start:
            return ""
        def pos(p):  # file offset of base p
            return offset + p // lbases * lwidth + p % lbases
        self._fh.seek(pos(start))
        raw = self._fh.read(pos(end) - pos(start))
        return raw.decode("ascii", "replace").replace("\n", "").replace("\r", "").upper()

    def close(self) -> None:
        self._fh.close()


def revcomp(s: str) -> str:
    return s.translate(RCT)[::-1]
