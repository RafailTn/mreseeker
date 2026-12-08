"""Canonical seed-site rules, self-contained for src/viral/.

Ported verbatim (apart from the docstring) from the implementation used by the
3'UTR-context work in the sibling `mre_windows` worktree
(`mreseeker/src/utr_context/common.py`), so the site classes here are the same ones
every earlier MRESeeker analysis used. Kept here rather than imported so that
`src/viral/` runs from a clean clone of the `cnn` branch alone.
"""
from __future__ import annotations

RCT = str.maketrans("ACGTN", "TGCAN")

# TargetScan's site weights, as used across the repression benchmarks.
SITE_W = {"8mer": 3.0, "7mer-m8": 2.0, "7mer-A1": 1.5, "6mer": 0.5}


def rc(s: str) -> str:
    """Reverse complement of a DNA string."""
    return s.translate(RCT)[::-1]


def dna(s: str) -> str:
    """Upper-case DNA: RNA input is accepted and U is folded to T."""
    return str(s).upper().replace("U", "T")


def seed7(m: str) -> str:
    """The 7-mer seed of a miRNA: nucleotides 2-8, 5'->3'."""
    return dna(m)[1:8]


def sites(t: str, m: str) -> list[tuple[int, int, str]]:
    """All canonical seed sites of miRNA *m* (5'->3', DNA) in target *t* (mRNA sense, DNA).

    Returns ``(lo, hi, kind)`` with span ``[lo, hi)`` in *t* and kind in
    ``{8mer, 7mer-m8, 7mer-A1, 6mer}``. Every one of these contains the 6mer pairing
    miRNA nt 2-7, so they are found from that core: the nt 5' of it pairs with miRNA
    nt 8, the nt 3' of it is the A1 position.
    """
    t, m = dna(t), dna(m)
    if len(m) < 8:
        return []
    k6 = rc(m[1:7])
    p8 = rc(m[7])
    out, j = [], t.find(k6)
    while j >= 0:
        m8 = j > 0 and t[j - 1] == p8
        a1 = j + 6 < len(t) and t[j + 6] == "A"
        kind = "8mer" if (m8 and a1) else "7mer-m8" if m8 else "7mer-A1" if a1 else "6mer"
        out.append((j - (1 if m8 else 0), j + 6 + (1 if a1 else 0), kind))
        j = t.find(k6, j + 1)
    return out


def best_site(t: str, m: str) -> str:
    """The strongest canonical site class in *t*, or ``"none"`` if there is none."""
    k = [s[2] for s in sites(t, m)]
    return max(k, key=SITE_W.get) if k else "none"


def seed_score(t: str, m: str) -> float:
    """Weighted canonical-site count: the seed-only baseline used elsewhere in the repo."""
    return sum(SITE_W[k] for _, _, k in sites(t, m))
