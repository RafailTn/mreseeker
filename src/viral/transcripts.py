"""Transcript models from a GENCODE GTF: transcript<->genome, and region labels.

Why this exists. The qCLASH hybrid tables (``hyb_sites.py``) locate the target half of a
chimeric read **on the transcript**, as ``ENST…`` plus a 1-based span along the mature
RNA. Every other site source in ``src/viral/`` -- TarBase and microT-CNN's own sheet --
gives genomic coordinates, and ``build_windows.py`` cuts its 50-nt windows out of hg38.
Rather than give the hybrid arm a second window cutter, which would make it incomparable
with the other site sets for no good reason, this module lifts transcript coordinates to
the genome so the hybrid sites flow through the unchanged pipeline.

It also answers the question TarBase answers with its ``gene_location`` column -- is the
site in the 5'UTR, the CDS or the 3'UTR -- from the transcript-relative CDS span, using
the same vocabulary (``3UTR``/``CDS``/``5UTR``) that ``eval_viral.strata`` splits on.

The GTF parse takes about half a minute and three callers need it, so the built index is
cached as a pickle keyed on the GTF's path, size and mtime. Delete
``data/viral/ref/transcripts_*.pkl`` to force a rebuild.

    from transcripts import Transcripts
    tx = Transcripts()
    tx.to_genome("ENST00000267079", 1500)      # -> ("chr12", 53481234, "-")
    tx.span_to_genome("ENST00000267079", 1500, 1520)
    tx.region("ENST00000267079", 1500)         # -> "3UTR"
"""
from __future__ import annotations

import gzip
import os
import pickle
from pathlib import Path

GTF = os.environ.get("GENCODE_GTF",
                     "/mnt/raid1/rafail/aluaca/ref/gencode.v47.primary_assembly.annotation.gtf.gz")
CACHE_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "viral" / "ref"


_COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def _rc(s: str) -> str:
    """Reverse complement. Local so this module stays free of genome.py imports."""
    return s.translate(_COMP)[::-1]


class Transcript:
    """One transcript: exons in genomic order, plus the CDS extent if it has one.

    ``exons`` are 0-based half-open genomic intervals. ``cds_lo``/``cds_hi`` bound the
    CDS genomically (not per-exon), which is all the region label needs.
    """
    __slots__ = ("chrom", "strand", "exons", "cds_lo", "cds_hi", "gene_id", "gene_name",
                 "_cum", "length")

    def __init__(self, chrom: str, strand: str, gene_id: str, gene_name: str):
        self.chrom, self.strand = chrom, strand
        self.gene_id, self.gene_name = gene_id, gene_name
        self.exons: list[tuple[int, int]] = []
        self.cds_lo: int | None = None
        self.cds_hi: int | None = None
        self._cum: list[int] = []
        self.length = 0

    def finalise(self) -> None:
        """Sort exons into **transcript** order and build the cumulative-length table."""
        self.exons.sort(reverse=self.strand == "-")
        self._cum, n = [], 0
        for lo, hi in self.exons:
            self._cum.append(n)
            n += hi - lo
        self.length = n

    # ---------------------------------------------------------------- coordinates
    def to_genome(self, tpos: int) -> int | None:
        """Genomic 0-based position of 1-based transcript position *tpos*."""
        if not 1 <= tpos <= self.length:
            return None
        off = tpos - 1
        for (lo, hi), c in zip(self.exons, self._cum):
            n = hi - lo
            if off < c + n:
                d = off - c
                return lo + d if self.strand == "+" else hi - 1 - d
        return None

    def to_transcript(self, gpos: int) -> int | None:
        """1-based transcript position of 0-based genomic position *gpos*, or None.

        The inverse of :meth:`to_genome`. None when *gpos* falls in an intron or outside
        the transcript, which is the caller's signal that the site cannot be placed in
        spliced space at all.
        """
        for (lo, hi), c in zip(self.exons, self._cum):
            if lo <= gpos < hi:
                d = gpos - lo if self.strand == "+" else hi - 1 - gpos
                return c + d + 1
        return None

    def spliced(self, fa, win: int, gmid: int) -> str | None:
        """A *win*-nt window of **spliced** sequence centred on genomic position *gmid*.

        Returns the mRNA 5'->3', so it is directly comparable with
        ``build_windows.cut``, which cuts the same window genomically and reverse
        complements on the minus strand. The centre is placed at the same offset the
        genomic cut puts it: ``cut`` fetches ``[mid-win//2, mid+win//2)`` and then
        revcomps, so the centre base lands at index ``win//2`` on the plus strand and
        ``win - 1 - win//2`` on the minus strand. None when the site is intronic or the
        window would run off either end of the transcript -- padding it would invent
        sequence, and falling back to genomic silently would defeat the comparison.
        """
        tm = self.to_transcript(gmid)
        if tm is None:
            return None
        off = win // 2 if self.strand == "+" else win - 1 - win // 2
        t0 = tm - off                                   # 1-based first position
        if t0 < 1 or t0 + win - 1 > self.length:
            return None
        seq = []
        for (lo, hi), c in zip(self.exons, self._cum):
            n = hi - lo
            a0, b0 = max(t0 - 1, c), min(t0 - 1 + win, c + n)
            if a0 >= b0:
                continue
            if self.strand == "+":
                seq.append(fa.fetch(self.chrom, lo + (a0 - c), lo + (b0 - c)))
            else:
                seq.append(_rc(fa.fetch(self.chrom, hi - (b0 - c), hi - (a0 - c))))
        out = "".join(seq)
        return out if len(out) == win else None

    def exon_of(self, tpos: int) -> int | None:
        """Index into ``exons`` (transcript order) holding 1-based position *tpos*."""
        if not 1 <= tpos <= self.length:
            return None
        off = tpos - 1
        for i, ((lo, hi), c) in enumerate(zip(self.exons, self._cum)):
            if off < c + (hi - lo):
                return i
        return None

    def span_to_genome(self, t1: int, t2: int) -> tuple[int, int, bool] | None:
        """Genomic ``(lo, hi, spans_junction)`` for the 1-based inclusive span [t1, t2].

        ``lo``/``hi`` are 0-based half-open and always ascending, whatever the strand, so
        they drop straight into ``build_windows.cut``. ``spans_junction`` is True when the
        span crosses an exon boundary -- then the genomic interval covers intronic
        sequence the chimeric read never contained, and the 50-nt window cut around its
        midpoint is not the RNA the miRNA met. The caller decides what to do with those;
        this module only reports them.
        """
        a, b = self.to_genome(t1), self.to_genome(t2)
        if a is None or b is None:
            return None
        lo, hi = (a, b) if a <= b else (b, a)
        return lo, hi + 1, self.exon_of(t1) != self.exon_of(t2)

    # -------------------------------------------------------------------- regions
    def region(self, tpos: int) -> str:
        """``5UTR`` / ``CDS`` / ``3UTR``, or ``noncoding`` for a transcript without a CDS.

        Decided on the genomic position against the CDS extent, which avoids having to
        convert the CDS itself into transcript space and is identical in effect.
        """
        if self.cds_lo is None:
            return "noncoding"
        g = self.to_genome(tpos)
        if g is None:
            return "noncoding"
        if self.cds_lo <= g < self.cds_hi:
            return "CDS"
        upstream = g < self.cds_lo if self.strand == "+" else g >= self.cds_hi
        return "5UTR" if upstream else "3UTR"

    def utr3(self) -> list[tuple[int, int]]:
        """Exonic 3'UTR intervals, 0-based half-open, in transcript order.

        Used by the gene-level arm, which scores every window of the 3'UTR rather than a
        single site.
        """
        if self.cds_lo is None:
            return []
        out = []
        for lo, hi in self.exons:
            a, b = (max(lo, self.cds_hi), hi) if self.strand == "+" else (lo, min(hi, self.cds_lo))
            if b > a:
                out.append((a, b))
        return out


def _parse(gtf: str) -> dict[str, Transcript]:
    """Build the transcript index from ``exon`` and ``CDS`` lines of a GENCODE GTF."""
    tx: dict[str, Transcript] = {}
    opener = gzip.open if str(gtf).endswith(".gz") else open
    with opener(gtf, "rt") as fh:
        for line in fh:
            if line[0] == "#":
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9 or f[2] not in ("exon", "CDS"):
                continue
            attr = f[8]
            try:
                tid = attr.split('transcript_id "')[1].split('"')[0].split(".")[0]
            except IndexError:
                continue
            t = tx.get(tid)
            if t is None:
                gid = attr.split('gene_id "')[1].split('"')[0]
                gname = (attr.split('gene_name "')[1].split('"')[0]
                         if 'gene_name "' in attr else gid)
                t = tx[tid] = Transcript(f[0], f[6], gid, gname)
            lo, hi = int(f[3]) - 1, int(f[4])      # GTF is 1-based inclusive
            if f[2] == "exon":
                t.exons.append((lo, hi))
            else:
                t.cds_lo = lo if t.cds_lo is None else min(t.cds_lo, lo)
                t.cds_hi = hi if t.cds_hi is None else max(t.cds_hi, hi)
    for t in tx.values():
        t.finalise()
    return tx


class Transcripts:
    """The index, cached on disk. Keys are **unversioned** ENST ids.

    Unversioned because the hybrid tables were produced against an older Ensembl release
    and carry no version suffix. A transcript whose id has since been retired is simply
    absent; ``hyb_sites.py`` reports that retention rate rather than hiding it, since a
    low rate would silently bias the site set towards whatever survived.
    """

    def __init__(self, gtf: str = GTF, cache_dir: Path = CACHE_DIR):
        p = Path(gtf)
        if not p.exists():
            raise FileNotFoundError(
                f"{p} not found -- set GENCODE_GTF (see src/viral/fetch_data.sh)")
        st = p.stat()
        cache = Path(cache_dir) / f"transcripts_{p.name}_{st.st_size}_{int(st.st_mtime)}.pkl"
        if cache.exists():
            with cache.open("rb") as fh:
                self.tx = pickle.load(fh)
        else:
            self.tx = _parse(gtf)
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".tmp")
            with tmp.open("wb") as fh:
                pickle.dump(self.tx, fh, protocol=4)
            tmp.replace(cache)

    def __contains__(self, enst: str) -> bool:
        return enst.split(".")[0] in self.tx

    def __len__(self) -> int:
        return len(self.tx)

    def get(self, enst: str) -> Transcript | None:
        return self.tx.get(enst.split(".")[0])

    # Thin pass-throughs, so callers need not reach for the Transcript object.
    def to_genome(self, enst: str, tpos: int):
        t = self.get(enst)
        return None if t is None else (t.chrom, t.to_genome(tpos), t.strand)

    def span_to_genome(self, enst: str, t1: int, t2: int):
        t = self.get(enst)
        if t is None:
            return None
        s = t.span_to_genome(t1, t2)
        return None if s is None else (t.chrom, s[0], s[1], t.strand, s[2])

    def region(self, enst: str, tpos: int) -> str:
        t = self.get(enst)
        return "unknown" if t is None else t.region(tpos)


if __name__ == "__main__":
    # Import through the module's real name, not __main__: the index is cached with
    # pickle, and a class pickled as ``__main__.Transcript`` cannot be loaded by any
    # other caller. Running this file directly must write the same cache everyone reads.
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from transcripts import Transcripts as _T

    tx = _T()
    print(f"{len(tx)} transcripts indexed from {GTF}")
    for enst in ("ENST00000267079", "ENST00000215659"):
        t = tx.get(enst)
        if t is None:
            print(f"  {enst}: absent")
            continue
        print(f"  {enst} {t.gene_name} {t.chrom}{t.strand} len={t.length} "
              f"exons={len(t.exons)} cds={t.cds_lo}-{t.cds_hi} "
              f"region@100={t.region(100)} region@{t.length}={t.region(t.length)}")
