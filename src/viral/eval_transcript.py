#!/usr/bin/env python3
"""The gene-level arm: is this gene a target of this viral miRNA at all?

Every other set in ``src/viral/`` scores a known 50-nt window. This one is handed a gene
and a miRNA and must decide whether they interact -- the question most published viral
miRNA evidence actually supports, and the one a biologist asks. The pair's score is the
**best window** of its 3'UTR: tile the 3'UTR at ``--stride``, score every window, take the
maximum.

Positives come from ``gene_pairs.py`` (Ungerleider 2021 hybrid tables, EBV + KSHV).
Negatives are genes never reported as targets of that miRNA, **matched on 3'UTR length**.

The length matching is not a detail, it is the whole validity of the arm
-------------------------------------------------------------------------
A maximum over N windows grows with N. Without length matching, "which gene is targeted"
degenerates into "which gene has the longer 3'UTR", and *every* predictor -- including a
uniform random one -- scores well above chance for a reason that has nothing to do with
binding. So:

* each negative is drawn to match its positive's 3'UTR length within ``--length-tol``;
* the realised length distributions of both classes are printed;
* ``Random`` is reported alongside the real predictors and **must land at AUROC ~ 0.5**.
  If it does not, the matching failed and the arm's numbers are void, not interesting.

Usage
-----
    # 1. build the window table (cnn env is fine; it only reads the genome)
    pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 \\
        src/viral/eval_transcript.py build

    # 2. score it with the same predictors and the same code path as every other set
    pixi run --frozen --manifest-path dependencies/mirbench/pixi.toml python3 src/viral/eval_viral.py predict \\
        TargetScanCnn_McGeary2019 Random        # Seed6mer/MRESeeker run under pixi
    pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 \\
        src/viral/eval_viral.py predict MRESeeker

    # 3. roll windows up to pairs
    pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 \\
        src/viral/eval_transcript.py score

``genelevel`` is in ``eval_viral.PREDICT_ONLY``, not ``SETS``: the shared predict path
caches its scores like any other set, but the window-level AUROC of a gene-level task is
meaningless, so ``eval_viral.py score`` leaves it alone and this script aggregates it.
"""
from __future__ import annotations

import argparse
import hashlib
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from genome import Fasta, revcomp          # noqa: E402
from sites import dna                      # noqa: E402
from transcripts import Transcripts        # noqa: E402

ROOT = _HERE.parent.parent
D = ROOT / "data" / "viral"
WIN = 50
SET = "genelevel"
OUT = ROOT / "results" / "viral_genelevel.csv"


def _rng(key: str) -> random.Random:
    """Deterministic RNG, keyed as make_negatives.py keys its own samplers."""
    return random.Random(int(hashlib.sha256(key.encode()).hexdigest(), 16) % (2 ** 32 - 1))


def mature_seqs(path: Path) -> dict[str, str]:
    """``{miRBase name: DNA sequence}``, every organism."""
    out, name = {}, None
    for line in Path(path).read_text().splitlines():
        if line.startswith(">"):
            name = line[1:].split()[0]
        elif name:
            out[name] = dna(line.strip())
            name = None
    return out


def utr3_index(tx: Transcripts, fa: Fasta) -> dict[str, tuple[str, str]]:
    """``{gene symbol: (transcript id, 3'UTR sequence)}``, longest 3'UTR per gene.

    One transcript per gene, because the evidence is per gene: a pair-level call carries
    no isoform information, so picking the longest 3'UTR is the choice that gives the
    model the most chance to find the site rather than the least.
    """
    best: dict[str, tuple[int, str]] = {}
    for tid, t in tx.tx.items():
        if t.cds_lo is None:
            continue
        spans = t.utr3()
        n = sum(hi - lo for lo, hi in spans)
        if n < WIN:
            continue
        cur = best.get(t.gene_name)
        if cur is None or n > cur[0]:
            best[t.gene_name] = (n, tid)
    out = {}
    for sym, (_n, tid) in best.items():
        t = tx.tx[tid]
        spans = t.utr3()
        spans.sort(reverse=t.strand == "-")
        parts = [fa.fetch(t.chrom, lo, hi) if t.strand == "+"
                 else revcomp(fa.fetch(t.chrom, lo, hi)) for lo, hi in spans]
        seq = "".join(parts).upper()
        if len(seq) >= WIN:
            out[sym] = (tid, seq)
    return out


def tile(seq: str, stride: int) -> list[str]:
    """Every ``WIN``-nt window of *seq* at *stride*, including one flush with the 3' end."""
    if len(seq) < WIN:
        return []
    starts = list(range(0, len(seq) - WIN + 1, stride))
    if starts[-1] != len(seq) - WIN:
        starts.append(len(seq) - WIN)
    return [seq[s:s + WIN] for s in starts]


# ------------------------------------------------------------------------------- build
def cmd_build(a) -> None:
    pairs = pd.read_csv(a.pairs, sep="\t")
    pairs = pairs[pairs.virus.isin([v.strip() for v in a.viruses.split(",")])]
    mats = mature_seqs(Path(a.mature))

    def resolve(name: str) -> str | None:
        """miRBase sequence for a name that may predate the -5p/-3p convention.

        The hybrid tables name some miRNAs without an arm suffix (``ebv-miR-BART12``)
        where miRBase v22.1 only has the suffixed forms. Adding a suffix is safe **only
        when exactly one arm exists**: where both do, which arm was sequenced is genuinely
        unknown from a pair-level table, and guessing would assign the wrong seed -- the
        one quantity this benchmark's strata are built on. Those pairs are dropped.
        """
        if name in mats:
            return mats[name]
        arms = [s for s in (f"{name}-5p", f"{name}-3p") if s in mats]
        return mats[arms[0]] if len(arms) == 1 else None

    pairs["mirna_seq"] = pairs.mirna_name.map(resolve)
    miss = pairs.mirna_seq.isna()
    if miss.any():
        amb = sorted(set(pairs.mirna_name[miss]))
        print(f"  {int(miss.sum())} pairs dropped: miRNA arm unresolvable in miRBase "
              f"v22.1 ({len(amb)} names, e.g. {amb[:5]})")
        pairs = pairs[~miss]

    print("indexing 3'UTRs ...", flush=True)
    utr = utr3_index(Transcripts(), Fasta())
    print(f"  {len(utr)} genes with a >= {WIN}-nt 3'UTR")

    known = pairs.groupby("mirna_name").gene_name.apply(set).to_dict()
    # Captured before the per-miRNA cap below: the decoy pool should be every gene these
    # libraries ever showed a viral hybrid for, not just the few hundred that survive the
    # cap on positives. Computing it after the cap shrinks the pool ~5x and tightens the
    # length matching for no reason.
    all_targeted = set(pairs.gene_name)
    pairs = pairs[pairs.gene_name.isin(utr)]
    print(f"  {len(pairs)} pairs whose gene has a usable 3'UTR")

    # Best-attested positives first: hybrid CPM is the only support measure this table has.
    pairs = pairs.sort_values("hybrid_cpm", ascending=False)
    if a.max_pairs_per_mirna:
        pairs = pairs.groupby("mirna_name", sort=False).head(a.max_pairs_per_mirna)
    pairs = pairs.reset_index(drop=True)
    print(f"  {len(pairs)} positives after capping at {a.max_pairs_per_mirna}/miRNA")

    lens = {g: len(utr[g][1]) for g in utr}
    # The negative pool, and this is the gene-level analogue of the twin construction.
    # Drawing decoys from all 19k genes would confound the task with expression and
    # AGO accessibility: a gene that is never hit by any miRNA in these libraries may
    # simply not be transcribed in these cells, and "is this gene expressed" is a much
    # easier question than "does this miRNA bind it". Restricting decoys to genes that
    # *are* targets of some other viral miRNA in the same data holds that constant, so
    # the only thing left to separate is which miRNA. --decoy-pool all reverts to the
    # naive version if you want to see the difference.
    targeted = all_targeted if a.decoy_pool == "targeted" else set(utr)
    pool_genes = [g for g in utr if g in targeted]
    print(f"  decoy pool ({a.decoy_pool}): {len(pool_genes)} genes")
    by_len = sorted(((g, lens[g]) for g in pool_genes), key=lambda kv: kv[1])
    arr_len = np.array([v for _k, v in by_len])
    names = [k for k, _v in by_len]

    rows, meta = [], []
    n_nolen = 0
    for i, r in pairs.iterrows():
        gpos = r.gene_name
        forbidden = known.get(r.mirna_name, set())
        target = lens[gpos]
        # Walk outwards from the matching length until an eligible gene turns up, so the
        # tolerance is only widened when it has to be -- and record when it was.
        lo = int(np.searchsorted(arr_len, target * (1 - a.length_tol)))
        hi = int(np.searchsorted(arr_len, target * (1 + a.length_tol)))
        cand = [names[j] for j in range(lo, hi) if names[j] not in forbidden
                and names[j] != gpos]
        rng = _rng(f"{r.mirna_name}|{gpos}")
        if not cand:
            n_nolen += 1
            cand = [g for g in names if g not in forbidden and g != gpos]
        gneg = rng.choice(cand)
        for lab, g in ((1, gpos), (0, gneg)):
            tid, seq = utr[g]
            ws = tile(seq, a.stride)
            pid = f"{r.mirna_name}|{g}|{lab}"
            for w in ws:
                rows.append({"gene": w, "noncodingRNA": r.mirna_seq,
                             "noncodingRNA_fam": r.mirna_name, "label": lab})
                meta.append({"pair_id": pid, "label": lab, "mirna_name": r.mirna_name,
                             "gene_name": g, "virus": r.virus, "transcript_id": tid,
                             "utr_len": len(seq), "n_windows": len(ws)})
    df = pd.DataFrame(rows)
    md = pd.DataFrame(meta)
    bad = df.gene.str.len().ne(WIN) | df.gene.str.contains("[^ACGTU]", regex=True)
    if bad.any():
        print(f"  dropping {int(bad.sum())} windows that are short or non-ACGT")
        df, md = df[~bad].reset_index(drop=True), md[~bad].reset_index(drop=True)

    D.mkdir(parents=True, exist_ok=True)
    df.to_csv(D / f"{SET}.tsv", sep="\t", index=False)
    md.to_csv(D / f"{SET}_pairs.tsv", sep="\t", index=False)

    pp = md.drop_duplicates("pair_id")
    print(f"\nwrote {len(df):,} windows over {len(pp):,} pairs -> {D}/{SET}.tsv")
    print(f"      row-aligned pair map -> {D}/{SET}_pairs.tsv")
    if n_nolen:
        print(f"  {n_nolen} negatives needed the length tolerance widened past "
              f"{a.length_tol:.0%}")
    for lab, g in pp.groupby("label"):
        print(f"  label={lab}: {len(g):>5} pairs, 3'UTR length "
              f"median {g.utr_len.median():.0f} "
              f"[{g.utr_len.quantile(.1):.0f}, {g.utr_len.quantile(.9):.0f}], "
              f"windows/pair median {g.n_windows.median():.0f}")
    d = (pp[pp.label == 1].utr_len.median() - pp[pp.label == 0].utr_len.median())
    print(f"  median 3'UTR length difference positives - negatives: {d:+.0f} nt "
          f"(must be near 0, or the task measures UTR length)")


# ------------------------------------------------------------------------------- score
def cmd_score(a) -> None:
    from sklearn.metrics import average_precision_score, roc_auc_score

    md = pd.read_csv(D / f"{SET}_pairs.tsv", sep="\t")
    preds = sorted(p.name[len("pred_"):-len(f"_{SET}.npy")]
                   for p in D.glob(f"pred_*_{SET}.npy"))
    if not preds:
        sys.exit(f"no predictions: run `eval_viral.py predict` first ({D}/pred_*_{SET}.npy)")
    print(f"predictors: {preds}")

    rows = []
    for name in preds:
        s = np.load(D / f"pred_{name}_{SET}.npy")
        if len(s) != len(md):
            print(f"  SKIP {name}: {len(s)} scores for {len(md)} windows")
            continue
        t = md.assign(score=s)
        # The pair's score is its best window: the model is asked whether the gene is a
        # target anywhere, not whether a particular window is the site.
        agg = t.groupby("pair_id").agg(score=("score", "max"), label=("label", "first"),
                                       virus=("virus", "first"),
                                       utr_len=("utr_len", "first"),
                                       n_windows=("n_windows", "first")).reset_index()
        for stratum, sub in [("all", agg)] + [(v, g) for v, g in agg.groupby("virus")]:
            if sub.label.nunique() < 2:
                continue
            y, v = sub.label.to_numpy(), sub.score.to_numpy()
            # Does the score track 3'UTR length? If it does on a length-matched set, the
            # aggregation is leaking the thing the matching was meant to remove.
            lc = float(np.corrcoef(v, sub.n_windows.to_numpy())[0, 1]) \
                if sub.n_windows.std() > 0 else float("nan")
            rows.append(dict(dataset=SET, stratum=stratum, predictor=name,
                             n_pairs=len(sub), n_positive=int((y == 1).sum()),
                             average_precision=average_precision_score(y, v),
                             roc_auc=roc_auc_score(y, v),
                             corr_score_nwindows=lc))
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(out.round(4).to_string(index=False))
    r = out[(out.predictor == "Random") & (out.stratum == "all")]
    if len(r):
        auc = float(r.roc_auc.iloc[0])
        verdict = "PASS" if abs(auc - 0.5) < 0.03 else "FAIL"
        print(f"\nlength-matching check: Random AUROC = {auc:.4f} -> {verdict}")
        if verdict == "FAIL":
            print("  FAIL means the max-over-windows score still tracks 3'UTR length, so "
                  "every number in this table is about length, not binding. Void the arm "
                  "rather than reporting it.")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "score"])
    ap.add_argument("--pairs", default=f"{ROOT}/data/viral/gene_pairs.tsv")
    ap.add_argument("--mature", default=f"{ROOT}/data/viral/ref/mature.fa")
    ap.add_argument("--viruses", default="EBV,KSHV")
    ap.add_argument("--stride", type=int, default=25,
                    help="Window stride along the 3'UTR. 25 = 50% overlap, so no site "
                         "falls entirely between two windows.")
    ap.add_argument("--max-pairs-per-mirna", type=int, default=40,
                    help="Cap on positives per miRNA, best-attested first. The full table "
                         "is 25k pairs, which at ~60 windows each would be 3M rows and "
                         "days of TargetScanCnn time for no extra resolution.")
    ap.add_argument("--decoy-pool", default="targeted", choices=["targeted", "all"],
                    help="targeted: decoys are genes hit by some OTHER viral miRNA in "
                         "these libraries, which holds expression and AGO accessibility "
                         "roughly constant. all: any gene with a 3'UTR -- easier, and "
                         "partly a test of whether the gene is expressed at all.")
    ap.add_argument("--length-tol", type=float, default=0.10,
                    help="Fractional 3'UTR-length window a negative must fall in.")
    a = ap.parse_args()
    (cmd_build if a.cmd == "build" else cmd_score)(a)
