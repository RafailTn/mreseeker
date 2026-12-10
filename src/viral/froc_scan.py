#!/usr/bin/env python3
"""Free-response detection of viral MREs by scanning whole 3'UTRs / transcripts.

Twin AUC asks a model to rank one positive window above one matched decoy. That is the
right test for *discrimination*, but it is not the task anyone actually runs: there, you
are handed a transcript and a miRNA repertoire and asked **where the sites are**, with
every non-site window competing. Recall measured that way falls well below twin AUC, and
the size of that gap is the quantity of interest.

So: slide a 50-nt window across the search space, score every (window, miRNA) pair, and
count how many of the qCLASH-called sites each model recovers --- at an operating point
matched across models by **false calls per Mb of scanned sequence**.

    python3 src/viral/froc_scan.py build   --arm utr3
    python3 src/viral/froc_scan.py predict MRESeeker Seed6mer Random --arm utr3
    python3 src/viral/froc_scan.py score   --arm utr3
    python3 src/viral/froc_scan.py ladder  --arm utr3

Two arms, because the positives are not where a textbook would put them:

``utr3``
    Per-gene genomic union of the 3'UTRs of transcripts carrying a 3'UTR positive:
    1 260 genes, ~2.98 Mb, 2 573 positive interactions, 20 KSHV miRNAs. The clean,
    biologically standard search space --- and it caps at 2 573, which is why the ladder
    here runs 500..2 500 rather than 2 000..10 000.
``all``
    Per-gene union of **all exons** of transcripts carrying any positive: 3 460 genes,
    ~14.4 Mb, 10 880 positives, 21 miRNAs. Reaches the full 2 000..10 000 ladder. These
    are qCLASH hybrids and ~70% sit in CDS, so this is arguably the honest target space
    even though a 3'UTR-centric pipeline would never scan it.

Design decisions the numbers depend on
--------------------------------------
**Matched false-call budget, not a fixed threshold.** A model that calls everything a
site "finds" every positive. That is exactly the critique `results/viral/README.md`
levels at microT-CNN's reported recall, so the same standard applies here: each model's
threshold is set so the whole scan yields the same false calls per Mb. Raw cutoffs are
not comparable across predictors anyway (TargetScanCnn emits a log-scale K_D, the seed
baseline emits small integers).

**A detection is a run of windows, not a window.** At step 10 with a 50-nt window, one
site is covered by ~8 overlapping windows. Charging each passing window separately would
inflate false calls ~8x and make the budget uninterpretable. Passing windows are
therefore clustered into maximal consecutive runs within one (gene, interval, miRNA);
each run is one predicted site. A run overlapping a called MRE is a hit; a run
overlapping none is one false call.

**Each positive counts once.** A positive is recovered if *any* scanned window whose
50-nt span overlaps its MRE span passes threshold, however many windows do. Runs landing
on a positive are not charged as false calls.

**Per-gene genomic union, not per transcript.** Overlapping transcript UTRs re-cover the
same bases (~19% of the per-transcript 3'UTR total is duplicated). Scanning per
transcript would double-count both positives and false-call opportunity.

**The ladder is free.** Scores do not depend on the order genes are visited, so the scan
runs once and the ladder is then computed over many random gene orderings, giving each
rung a spread rather than one arbitrary draw.

Caveat for any write-up: unobserved windows are treated as negatives, but qCLASH is
sparse, so some are real sites that were never captured. False-call counts are therefore
an **upper bound** --- the standard incomplete-ground-truth problem in free-response
analysis.
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from genome import Fasta, revcomp              # noqa: E402
from sites import dna, rc                      # noqa: E402
from transcripts import Transcripts            # noqa: E402

ROOT = _HERE.parent.parent
D = ROOT / "data" / "viral"
OUTD = D / "froc"
WIN = 50                      # window length, as build_windows.py cuts positives
STEP = 10                     # window centres every STEP bases
CHUNK = 400_000               # rows per predictor call
# Operating points, as a multiple of the number of positives in the arm. Expressing the
# budget this way rather than per-Mb is what makes it interpretable: positive density
# here is ~860 per Mb (20 miRNAs searched over the same sequence), so a per-Mb budget in
# the usual single digits allows fewer detections than there are true sites and pins
# recall near zero by construction. "One false call per true site" is the natural unit.
# Expressed as multiples of P so the budget is interpretable ("one false call per true
# site"). Read the strict end: positives are only ~0.04% of the window x miRNA search
# space, so even 100xP is just ~4% of the negative slots and buys recall at ~0.8%
# precision -- a real measurement, but not a usable operating point. Precision and
# false-calls-per-hit are reported alongside recall for exactly this reason.
FP_RATIOS = (0.1, 1.0, 10.0, 100.0)
N_GRID = 240                  # threshold grid points for the FROC sweep
# Ceiling on the fraction of scanned windows a model may call at an operating
# point. Run-based detection counting is non-monotonic in the threshold: once
# adjacent runs merge, a model can cover nearly all the sequence in a few huge
# runs and be charged almost no false calls. Capping the call rate keeps the
# reported points in the regime where a detection still localises a site.
MAX_CALL_RATE = 0.10
LADDERS = {"utr3": (500, 1000, 1500, 2000, 2500),
           "all": (2000, 4000, 6000, 8000, 10000)}
N_PERM = 200                  # random gene orderings for the ladder
MIN2_POS = D / "kshv_hyb_min2_positives.tsv"
MIN2_META = D / "kshv_hyb_min2_meta.tsv"


# --------------------------------------------------------------- scan geometry
def union(iv: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge 0-based half-open intervals, ascending. ``[1,5)`` and ``[5,9)`` coalesce."""
    if not iv:
        return []
    iv = sorted(iv)
    out = []
    cs, ce = iv[0]
    for s, e in iv[1:]:
        if s > ce:
            out.append((cs, ce))
            cs, ce = s, e
        else:
            ce = max(ce, e)
    out.append((cs, ce))
    return out


def scan_space(arm: str, meta: pd.DataFrame, T: Transcripts):
    """Per-gene (chrom, strand, merged half-open intervals), and the positives in them.

    Strand and chromosome come from the GENCODE model, not from the site table, so the
    scanned sequence is cut in exactly the frame the annotation defines.
    """
    sub = meta if arm == "all" else meta[meta.gene_location == "3UTR"]
    info, iv = {}, collections.defaultdict(list)
    for t, g in sub[["transcript_id", "gene_id"]].drop_duplicates().itertuples(index=False):
        k = t.split(".")[0]
        if k not in T.tx:
            continue
        tx = T.tx[k]
        spans = tx.utr3() if arm == "utr3" else list(tx.exons)
        if not spans:
            continue
        iv[g] += spans
        info[g] = (tx.chrom, tx.strand)
    space = {g: (info[g][0], info[g][1], union(v)) for g, v in iv.items() if v}
    return space, sub.reset_index(drop=True)


def groups_of(space: dict, n_mir: int, step: int):
    """The deterministic row plan: gene (sorted), interval (ascending), miRNA, centre.

    Returns parallel arrays describing contiguous row blocks, one per
    (gene, interval, miRNA). miRNA sits *outside* centre so that the windows of one
    (gene, interval, miRNA) are consecutive rows --- which is what lets ``score``
    cluster passing windows into runs with no sorting.
    """
    genes = sorted(space)
    gi, ivi, mi, lo, n = [], [], [], [], []
    for a, g in enumerate(genes):
        for j, (s, e) in enumerate(space[g][2]):
            cnt = len(range(s, e, step))
            if not cnt:
                continue
            for m in range(n_mir):
                gi.append(a), ivi.append(j), mi.append(m), lo.append(s), n.append(cnt)
    off = np.r_[0, np.cumsum(n)]
    return (genes, np.array(gi, np.int32), np.array(ivi, np.int32),
            np.array(mi, np.int16), np.array(lo, np.int64), np.array(n, np.int64), off)


# ------------------------------------------------------------------ predictors
def seed6_scores(seqs: list[str], mir: str) -> np.ndarray:
    """6mer baseline: occurrences of the reverse complement of miRNA nt 2-7.

    The 6mer core is the pairing every canonical site class contains, so counting it is
    the most permissive seed rule available. A 7mer is far too rare to trace a curve
    across millions of windows --- it collapses to a single operating point --- which is
    why this arm uses a 6mer. The score is a small integer, so like any seed rule it can
    only step between a handful of operating points.
    """
    k6 = rc(dna(mir)[1:7])
    return np.array([s.count(k6) for s in seqs], dtype=np.float32)


def predict_chunk(name: str, df: pd.DataFrame, rng) -> np.ndarray:
    """Score one chunk. MRESeeker / Random / Seed6mer locally, anything else miRBench."""
    if name == "Random":
        return rng.random(len(df)).astype(np.float32)
    if name == "Seed6mer":
        out = np.empty(len(df), dtype=np.float32)
        seqs = df.gene.to_numpy()
        mirs = df.noncodingRNA.to_numpy()
        for mir in pd.unique(mirs):
            sel = mirs == mir
            out[sel] = seed6_scores(seqs[sel].tolist(), mir)
        return out
    import eval_viral
    return eval_viral.predict(name, df).astype(np.float32)


# ----------------------------------------------------------------------- build
def mirna_table() -> pd.DataFrame:
    """The KSHV miRNAs with their mature sequences, read off the positives table."""
    p = pd.read_csv(MIN2_POS, sep="\t")
    m = pd.read_csv(MIN2_META, sep="\t")
    if len(p) != len(m):
        sys.exit("positives and meta are not row-aligned -- rebuild them")
    t = pd.DataFrame({"mirna_name": m.mirna_name, "seq": p.noncodingRNA}).drop_duplicates()
    if t.mirna_name.duplicated().any():
        sys.exit("a miRNA name maps to more than one sequence")
    return t.sort_values("mirna_name").reset_index(drop=True)


def cmd_build(arm: str, step: int) -> None:
    T = Transcripts()
    meta = pd.read_csv(MIN2_META, sep="\t")
    space, pos = scan_space(arm, meta, T)
    mt = mirna_table()
    mirnas = [m for m in mt.mirna_name if m in set(pos.mirna_name)]
    genes, gi, ivi, mi, lo, n, off = groups_of(space, len(mirnas), step)
    bp = sum(e - s for _, _, ivs in space.values() for s, e in ivs)
    out = OUTD / arm
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "space.npz",
        genes=np.array(genes),
        chrom=np.array([space[g][0] for g in genes]),
        strand=np.array([space[g][1] for g in genes]),
        ivs=np.array([[a, s, e] for a, g in enumerate(genes) for s, e in space[g][2]],
                     dtype=np.int64),
        mirnas=np.array(mirnas), step=np.int64(step), bp=np.int64(bp))
    pos.to_csv(out / "positives.tsv", sep="\t", index=False)
    print(f"arm {arm}: {len(space):,} genes  {bp:,} bp  {len(mirnas)} miRNAs  "
          f"{len(pos):,} positives  {off[-1]:,} rows at step {step}")
    print(f"  -> {out}")


def load_space(arm: str):
    z = np.load(OUTD / arm / "space.npz", allow_pickle=False)
    genes = [str(g) for g in z["genes"]]
    chrom = {g: str(c) for g, c in zip(genes, z["chrom"])}
    strand = {g: str(s) for g, s in zip(genes, z["strand"])}
    ivs = collections.defaultdict(list)
    for a, s, e in z["ivs"]:
        ivs[genes[a]].append((int(s), int(e)))
    space = {g: (chrom[g], strand[g], ivs[g]) for g in genes}
    return space, [str(m) for m in z["mirnas"]], int(z["step"]), int(z["bp"])


def iter_chunks(arm: str, chunk: int = CHUNK):
    """Yield DataFrame[gene, noncodingRNA] chunks walking the planned row order.

    Sequence is cut exactly as ``build_windows.cut`` cuts a positive: 50 nt of hg38
    centred on the position, reverse-complemented on the minus strand. Windows running
    off a contig or containing a non-ACGT base are still emitted, so the row order stays
    a pure function of (space, mirnas, step); ``predict`` marks them invalid instead.
    One fetch per interval, then slicing --- a seek per window would dominate runtime.
    """
    space, mirnas, step, _ = load_space(arm)
    seqs = {m: s for m, s in mirna_table().itertuples(index=False)}
    fa = Fasta()
    bs, bm = [], []
    for g in sorted(space):
        c, strd, ivs = space[g]
        minus = strd == "-"
        for s, e in ivs:
            cs = list(range(s, e, step))
            if not cs:
                continue
            block = fa.fetch(c, s - WIN, e + WIN)
            base = s - WIN
            win = []
            for p in cs:
                a = p - WIN // 2 - base
                w = block[a:a + WIN]
                win.append(revcomp(w) if minus else w)
            for mir in mirnas:
                bs += win
                bm += [seqs[mir]] * len(win)
                if len(bs) >= chunk:
                    yield pd.DataFrame({"gene": bs, "noncodingRNA": bm})
                    bs, bm = [], []
    if bs:
        yield pd.DataFrame({"gene": bs, "noncodingRNA": bm})
    fa.close()


def cmd_predict(arm: str, names: list[str]) -> None:
    out = OUTD / arm
    todo = [n for n in names if not (out / f"scores_{n}.npy").exists()]
    if not todo:
        print("all requested models already scored")
        return
    rng = np.random.default_rng(0)
    acc = {n: [] for n in todo}
    valid, rows = [], 0
    for k, df in enumerate(iter_chunks(arm)):
        ok = ((df.gene.str.len() == WIN)
              & ~df.gene.str.contains("[^ACGT]", regex=True)).to_numpy()
        valid.append(ok)
        sub = df[ok].reset_index(drop=True)
        for n in todo:
            s = np.full(len(df), np.nan, dtype=np.float32)
            if len(sub):
                s[ok] = predict_chunk(n, sub, rng)
            acc[n].append(s)
        rows += len(df)
        print(f"  chunk {k:>4}  rows={rows:>12,}  valid={ok.mean():.3f}", flush=True)
    for n in todo:
        np.save(out / f"scores_{n}.npy", np.concatenate(acc[n]))
    if not (out / "valid.npy").exists():
        np.save(out / "valid.npy", np.concatenate(valid))
    print(f"scored {rows:,} rows for {', '.join(todo)} -> {out}")


# ----------------------------------------------------------------------- score
def index_arm(arm: str):
    """Row blocks, per-row centre, and each positive's overlapping row indices."""
    space, mirnas, step, bp = load_space(arm)
    genes, gi, ivi, mi, lo, n, off = groups_of(space, len(mirnas), step)
    gidx = {g: a for a, g in enumerate(genes)}
    # Row block lookup: (gene index, interval index, miRNA index) -> block number.
    blk = {(int(a), int(b), int(c)): k for k, (a, b, c) in enumerate(zip(gi, ivi, mi))}
    pos = pd.read_csv(OUTD / arm / "positives.tsv", sep="\t")
    midx = {m: i for i, m in enumerate(mirnas)}
    ivs_of = {g: space[g][2] for g in genes}
    # build_windows.py reads the site table one-based inclusive and cuts [mid-25, mid+25)
    # in 0-based coordinates, so a window centred at p spans [p-25, p+25) and overlaps
    # the MRE span [lo, hi) when p-25 < hi and p+25 > lo.
    pos_rows, keep = [], []
    for r in pos.itertuples(index=False):
        if r.mirna_name not in midx or r.gene_id not in gidx:
            continue
        m = midx[r.mirna_name]
        a, b = int(r.mre_start) - 1, int(r.mre_end)
        c_lo, c_hi = b - WIN // 2, a + WIN // 2     # centres with any overlap: (c_lo, c_hi)
        hit = []
        for j, (s, e) in enumerate(ivs_of[r.gene_id]):
            k = blk.get((gidx[r.gene_id], j, m))
            if k is None:
                continue
            cs = np.arange(s, e, step)
            sel = np.where((cs > c_lo) & (cs < c_hi))[0]
            if len(sel):
                hit += list(off[k] + sel)
        if hit:
            pos_rows.append(np.array(sorted(set(hit)), dtype=np.int64))
            keep.append(gidx[r.gene_id])
    # pos_gene is aligned with pos_rows by construction. The ladder must not rebuild it
    # from the positives table with its own filter: positives whose MRE falls outside the
    # scanned union are dropped here, and re-deriving the mapping would silently shift
    # every entry after the first drop.
    return dict(space=space, mirnas=mirnas, step=step, bp=bp, off=off, n=n, lo=lo,
                gi=gi, pos=pos, pos_rows=pos_rows, n_rows=int(off[-1]),
                pos_gene=np.array(keep, dtype=np.int64), genes=genes)


def centre_array(ix) -> np.ndarray:
    """Per-row window centre, in planned row order."""
    out = np.empty(ix["n_rows"], dtype=np.int64)
    for k in range(len(ix["n"])):
        a, b = ix["off"][k], ix["off"][k + 1]
        out[a:b] = ix["lo"][k] + ix["step"] * np.arange(b - a)
    return out


def evaluate(s: np.ndarray, thr: float, blk_start: np.ndarray,
             is_pos: np.ndarray, pos_rows: list[np.ndarray]):
    """(false-call runs, per-positive found flags) at threshold *thr*.

    Fully vectorised: a run begins at a passing row that is either preceded by a
    non-passing row or is the first row of its block. ``reduceat`` between consecutive
    run starts then asks whether each run touches a positive row --- trailing
    non-passing rows in the span contribute 0 because the operand is masked by
    ``passing``.
    """
    p = s >= thr
    if not p.any():
        return 0, np.zeros(len(pos_rows), dtype=bool), 0
    prev = np.empty_like(p)
    prev[0] = False
    prev[1:] = p[:-1]
    starts = np.where(p & (~prev | blk_start))[0]
    touch = (is_pos & p).astype(np.int8)
    hit_run = np.maximum.reduceat(touch, starts) > 0
    fc = int((~hit_run).sum())
    found = np.array([bool(p[r].any()) for r in pos_rows])
    return fc, found, int(p.sum())


def sweep(s, blk_start, is_pos, pos_rows, n_grid=N_GRID):
    """The whole FROC curve: (threshold, false calls, recall, found flags) per grid point.

    A grid over score *quantiles* rather than over the score range, so the points land
    where the scores actually are. Sweeping beats bisecting per budget: one pass yields
    every operating point, and the curve itself is the publishable object --- the budgets
    are just labelled points on it.
    """
    fin = s[np.isfinite(s)]
    # Linear quantiles alone cannot resolve the low-false-call end, which is the part of
    # a free-response curve that matters: with ~6M windows, the interesting thresholds
    # all sit in the extreme upper tail, and 240 evenly spaced quantiles step straight
    # from 0 false calls to tens of thousands. So sample the tail logarithmically too.
    lin = np.linspace(0.0, 1.0, n_grid // 3)
    tail = 1.0 - np.logspace(-7.0, -0.3, n_grid)
    lv = np.clip(np.concatenate([lin, tail]), 0.0, 1.0)
    qs = np.unique(np.quantile(fin, lv))
    # Drop the all-pass threshold. At or below the minimum score every valid window
    # passes, so each block collapses to one enormous run: recall is trivially 1 and the
    # false-call count is just the number of positive-free blocks. It is not an operating
    # point, and for a coarse integer score like the 6mer baseline it would otherwise be
    # the point nearest a large budget.
    qs = qs[qs > fin.min()]
    rows = []
    n_valid = int(np.isfinite(s).sum())
    for thr in qs[::-1]:
        fc, found, n_pass = evaluate(s, float(thr), blk_start, is_pos, pos_rows)
        rows.append((float(thr), fc, float(found.mean()), found,
                     n_pass / max(n_valid, 1)))
    return rows


def cmd_score(arm: str, names: list[str] | None) -> None:
    out = OUTD / arm
    ix = index_arm(arm)
    valid = np.load(out / "valid.npy")
    mb = ix["bp"] / 1e6
    pos_rows = ix["pos_rows"]
    is_pos = np.zeros(ix["n_rows"], dtype=bool)
    for r in pos_rows:
        is_pos[r] = True
    blk_start = np.zeros(ix["n_rows"], dtype=bool)
    blk_start[ix["off"][:-1]] = True
    have = names or sorted(p.name[len("scores_"):-len(".npy")]
                           for p in out.glob("scores_*.npy"))
    P = len(pos_rows)
    dropped = len(ix["pos"]) - P
    print(f"arm {arm}: {P:,} positives mapped to scanned windows"
          f"{f' ({dropped} fell outside the scanned union)' if dropped else ''}; "
          f"{ix['n_rows']:,} rows over {mb:.2f} Mb\n")
    curves, recs = [], []
    for n in have:
        s = np.load(out / f"scores_{n}.npy")
        s = np.where(valid & np.isfinite(s), s, -np.inf)
        pts = sweep(s, blk_start, is_pos, pos_rows)
        for thr, fc, rec, _, cr in pts:
            hit = int(round(rec * P))
            curves.append(dict(arm=arm, predictor=n, threshold=thr, false_calls=fc,
                               false_calls_per_mb=fc / mb, fp_per_positive=fc / P,
                               call_rate=cr, recall=rec, found=hit,
                               precision=hit / (hit + fc) if hit + fc else 0.0,
                               fp_per_hit=fc / hit if hit else float("nan")))
        for r in FP_RATIOS:
            tgt = r * P
            # Read the operating point as the *upper envelope*: the best recall any
            # threshold achieves without exceeding the budget. Picking the threshold
            # whose false-call count is nearest the budget would be wrong, because run
            # merging makes that count non-monotonic -- below some threshold adjacent
            # runs coalesce, so a few enormous runs blanket the scan while counting as
            # few detections, and recall looks excellent at an apparently modest budget.
            # The call-rate ceiling blocks that branch outright: a "detection" covering
            # a tenth of all windows is not a detection.
            ok = [t for t in pts if t[1] <= tgt and t[4] <= MAX_CALL_RATE]
            if not ok:
                ok = [min(pts, key=lambda t: t[1])]
            thr, fc, rec, found, cr = max(ok, key=lambda t: t[2])
            np.save(out / f"found_{n}_{r:g}.npy", found)
            hit = int(found.sum())
            recs.append(dict(arm=arm, predictor=n, fp_ratio=r, threshold=thr,
                             false_calls=fc, false_calls_per_mb=fc / mb,
                             call_rate=cr, positives=P, found=hit, recall=rec,
                             precision=hit / (hit + fc) if hit + fc else 0.0,
                             fp_per_hit=fc / hit if hit else float("nan")))
            print(f"  {n:14} FP<={r:>6g}xP  thr={thr:>10.4f}  fc={fc:>9,}  "
                  f"called={cr:>7.4f}  found={hit:>6,}/{P:,}  "
                  f"recall={rec:.4f}  prec={hit/(hit+fc) if hit+fc else 0:.4f}",
                  flush=True)
    pd.DataFrame(curves).to_csv(ROOT / "results" / f"viral_froc_curve_{arm}.csv",
                                index=False)
    pd.DataFrame(recs).to_csv(ROOT / "results" / f"viral_froc_{arm}.csv", index=False)
    print(f"\n-> results/viral_froc_{arm}.csv  +  viral_froc_curve_{arm}.csv")


# ---------------------------------------------------------------------- ladder
def cmd_ladder(arm: str, names: list[str] | None) -> None:
    """Positives recovered at each rung, averaged over random gene orderings.

    Scanning more genes exposes more positives; the rungs ask how many of the first
    N exposed each model had found. Because the scan is order-independent, the ordering
    is permuted cheaply --- so each rung gets a mean and a spread instead of resting on
    one arbitrary draw.
    """
    out = OUTD / arm
    ix = index_arm(arm)
    genes = ix["genes"]
    pg = ix["pos_gene"]            # gene index per kept positive, aligned with pos_rows
    # Predictor names may themselves contain underscores (TargetScanCnn_McGeary2019),
    # so strip the "found_" prefix and the trailing "_<ratio>" instead of splitting on
    # "_" -- that took the first field only, then silently `continue`d past the
    # predictor because found_TargetScanCnn_0.1.npy does not exist.
    have = names or sorted({p.stem[len("found_"):].rsplit("_", 1)[0]
                            for p in out.glob("found_*.npy")})
    rungs = LADDERS[arm]
    recs = []
    rng = np.random.default_rng(0)
    perms = [rng.permutation(len(genes)) for _ in range(N_PERM)]
    for n in have:
        for b in FP_RATIOS:
            f = out / f"found_{n}_{b:g}.npy"
            if not f.exists():
                continue
            found = np.load(f)
            tally = {r: [] for r in rungs}
            for perm in perms:
                rank = np.empty(len(genes), dtype=np.int64)
                rank[perm] = np.arange(len(genes))
                order = np.argsort(rank[pg], kind="stable")
                cum = np.cumsum(found[order])
                for r in rungs:
                    if r <= len(order):
                        tally[r].append(int(cum[r - 1]))
            for r in rungs:
                if not tally[r]:
                    continue
                v = np.array(tally[r])
                recs.append(dict(arm=arm, predictor=n, fp_ratio=b, rung=r,
                                 found_mean=v.mean(), found_sd=v.std(),
                                 found_lo=np.percentile(v, 2.5),
                                 found_hi=np.percentile(v, 97.5),
                                 recall=v.mean() / r))
    df = pd.DataFrame(recs)
    df.to_csv(ROOT / "results" / f"viral_froc_ladder_{arm}.csv", index=False)
    for b in FP_RATIOS:
        d = df[df.fp_ratio == b]
        if d.empty:
            continue
        print(f"\n=== {arm}, false calls = {b:g}x positives ===")
        print(d.pivot_table(index="predictor", columns="rung",
                            values="found_mean").round(1).to_string())
    print(f"\n-> results/viral_froc_ladder_{arm}.csv")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["build", "predict", "score", "ladder"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--arm", default="utr3", choices=["utr3", "all"])
    ap.add_argument("--step", type=int, default=STEP)
    a = ap.parse_args()
    if a.cmd == "build":
        cmd_build(a.arm, a.step)
    elif a.cmd == "predict":
        cmd_predict(a.arm, a.names or ["MRESeeker", "Seed6mer", "Random"])
    elif a.cmd == "score":
        cmd_score(a.arm, a.names or None)
    else:
        cmd_ladder(a.arm, a.names or None)


if __name__ == "__main__":
    main()
