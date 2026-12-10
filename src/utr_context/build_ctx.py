"""Emit the +/-500 nt spliced-3'UTR context tables the context CNN trains on.

    python3 src/utr_context/build_ctx.py [--half 500] [--only SET ...]

**3'UTR rows only.** A row is kept only if `build_utr.py` placed its window centre in the 3'UTR of a
MANE-Select (else Ensembl-canonical) protein-coding transcript. Rows in CDS, introns, 5'UTRs, ncRNAs or on
unplaced transcripts are dropped, so every arm trained from these tables is a 3'UTR model and the comparison
against it must use the same rows.

`gene_ctx` is `2*half + WIN` nt of *spliced* UTR (never genomic flanks: those cross exon junctions), with the
row's 50-nt window at offset `half`, so the label stays about the centre. Positions past either UTR end are
`N`, which the model's pair table and validity mask already treat as padding, and `n_left` / `n_right` record
how many there were. Rows whose window does not match the UTR sequence exactly (`match` false in the map,
~2%: windows crossing a UTR boundary or an exon junction) are dropped too, since their centre is not the
labelled window.

Writes data/utr_context/ctx<2*half+WIN>/<set>.tsv.gz with
  row gene gene_ctx noncodingRNA noncodingRNA_fam label chr start end strand tid w0 utr_len n_left n_right
`row` is the index into the source strata table, so predictions can be mapped back.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, FIT_SET, STRATA, TEST_SETS, TRAIN_SET, WIN, dna  # noqa: E402

KEEP = ["row", "gene", "gene_ctx", "noncodingRNA", "noncodingRNA_fam", "label", "chr", "start", "end",
        "strand", "tid", "w0", "utr_len", "n_left", "n_right"]


def shuffle_context(seqs, half, rng, keep=0):
    """Permute the context nucleotides of each row, keeping the central window and the N padding.

    The control for the context branch: composition per row and the padding geometry are preserved
    exactly, motif structure is destroyed. If an arm trained on these matches the arm trained on the
    real thing, the branch is reading composition, not sites.

    `keep` nt either side of the window are left INTACT. Use keep=0 for the plain control, and
    keep=120 for the clean one: the conv receptive field reaches ~120 nt past the window (measured:
    zero logit change at 120 nt, non-zero at 56), so with keep=0 the collapse mixes "the context
    branch lost its sites" with "the local pathway's near flank became noise" — a confound that
    also hits ctxN and base150, which have no context branch at all. keep=120 scrambles only what
    the context branch alone can see.
    """
    out = []
    for x in seqs:
        a = np.frombuffer(x.encode(), dtype="S1").copy()
        lo, hi = max(0, half - keep), min(len(a), half + WIN + keep)
        ctx = np.r_[np.arange(0, lo), np.arange(hi, len(a))]
        real = ctx[a[ctx] != b"N"]
        a[real] = a[rng.permutation(real)]
        out.append(a.tobytes().decode())
    return out


def build(s, utr, half, out_dir, shuffle=False, shuf_keep=0):
    cols = ["gene", "noncodingRNA", "noncodingRNA_fam", "label", "chr", "start", "end", "strand"]
    d = pd.read_csv(f"{STRATA}/{s}.tsv.gz", sep="\t", usecols=cols, low_memory=False)
    d.insert(0, "row", np.arange(len(d)))
    mp = pd.read_csv(f"{DATA}/map/{s}.tsv.gz", sep="\t", keep_default_na=False)
    n_all = len(d)
    d["tid"] = mp.tid.to_numpy(); d["w0"] = mp.w0.to_numpy()
    keep = (d.tid != "") & mp["match"].to_numpy().astype(bool)
    d = d[keep].reset_index(drop=True)

    seq = utr.seq
    ulen = utr.utr_len
    want = 2 * half + WIN
    out, nl, nr, ul = [], np.empty(len(d), int), np.empty(len(d), int), np.empty(len(d), int)
    for i, (tid, w0, g) in enumerate(zip(d.tid, d.w0, d.gene.map(dna))):
        t = seq[tid]
        lo = w0 - half
        left = max(0, -lo)                               # nt wanted before the UTR starts
        hi = lo + want
        right = max(0, hi - len(t))                      # nt wanted past the UTR end
        x = "N" * left + t[max(lo, 0):min(hi, len(t))] + "N" * right
        assert len(x) == want and x[half:half + WIN] == g, (s, i, tid, w0)
        out.append(x); nl[i] = left; nr[i] = right; ul[i] = ulen[tid]
    if shuffle:
        out = shuffle_context(out, half, np.random.default_rng(1234), keep=shuf_keep)
    d["gene_ctx"] = out; d["n_left"] = nl; d["n_right"] = nr; d["utr_len"] = ul
    f = f"{out_dir}/{s}.tsv.gz"
    d[KEEP].to_csv(f, sep="\t", index=False)
    print(f"{s}: {n_all} rows -> {len(d)} in a 3'UTR ({len(d) / n_all:.1%}); "
          f"padded on the left {np.mean(nl > 0):.1%}, right {np.mean(nr > 0):.1%}; "
          f"median UTR {int(np.median(ul))} nt; label mean {d.label.mean():.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--half", type=int, default=500, help="context nt on each side of the 50-nt window")
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--shuffle-keep", type=int, default=0, dest="keep",
                    help="nt either side of the window left intact when shuffling (120 = outside the "
                         "conv receptive field, the clean control); suffixes the output dir")
    ap.add_argument("--shuffle-context", action="store_true", dest="shuffle",
                    help="permute each row's context nucleotides (keeps the central window and the N "
                         "padding): the control arm's table, written to ctx<N>_shuf/")
    a = ap.parse_args()

    u = pd.read_csv(f"{DATA}/utr3.tsv.gz", sep="\t", usecols=["tid", "seq", "utr_len"])
    utr = argparse.Namespace(seq=dict(zip(u.tid, u.seq)), utr_len=dict(zip(u.tid, u.utr_len)))
    out_dir = f"{DATA}/ctx{2 * a.half + WIN}" + (
        ("_shuf" + (f"keep{a.keep}" if a.keep else "")) if a.shuffle else "")
    os.makedirs(out_dir, exist_ok=True)
    for s in (a.only or [TRAIN_SET, FIT_SET] + TEST_SETS):
        build(s, utr, a.half, out_dir, shuffle=a.shuffle, shuf_keep=a.keep)
    print(f"-> {out_dir}  (MRESEEKER_MRE_LEN={2 * a.half + WIN}, window at offset {a.half})")


if __name__ == "__main__":
    main()
