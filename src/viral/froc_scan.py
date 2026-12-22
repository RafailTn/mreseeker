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
site is covered by ~3.5-4.5 windows overlapping it by ≥20 nt. Charging each passing window
separately would inflate false calls and make the budget uninterpretable. Passing windows
are therefore clustered into maximal consecutive runs within one (gene, interval, miRNA);
each run is one predicted site. A run overlapping a called MRE is a hit; a run
overlapping none is one false call.

**Each positive counts once.** A positive footprint `[a, b)` is recovered if *any* scanned
50-nt window overlapping it by at least `min(20, b - a)` nt passes threshold, however many
windows do. Requiring ≥20 nt overlap keeps footprints longer than 50 nt (whose embedded
~7-22 nt target site still fits inside a 50-nt window) while excluding 1-nt edge grazes.
Runs landing on a positive are not charged as false calls.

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

import cachekey                               # noqa: E402
from genome import Fasta, revcomp              # noqa: E402
from sites import dna, rc                      # noqa: E402
from transcripts import Transcripts            # noqa: E402

ROOT = _HERE.parent.parent
D = ROOT / "data" / "viral"
OUTD = D / "froc"
WIN = 50                      # window length, as build_windows.py cuts positives
STEP = 10                     # window centres every STEP bases
MIN_OVERLAP = 20              # minimum bp overlap between a 50-nt window and an MRE
CHUNK = 400_000               # rows per predictor call
# Worker processes for the miRBench competitors (mirbench_parallel.py). 0/1 keeps the
# serial path; the local predictors ignore it. Scoring must be identical either way,
# which is why `--workers` is checked against the cached serial scores before a run.
WORKERS = 0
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
# Rungs are filtered by each dataset's own positive count, so a rung larger than P is
# simply dropped: KSHV (P = 2 573) keeps the first five, SNU719 (P = 15 834) uses all
# ten. The top five exist because the KSHV-sized rungs stop well short of SNU719's sites.
# The 15 000 rung is 94.7% of SNU719's positives, so it is near the full scan and
# its spread is not a sampling spread -- read it as the whole-dataset number.
LADDERS = {"utr3": (500, 1000, 1500, 2000, 2500, 5000, 7500, 10000, 12500, 15000),
           "all": (2000, 4000, 6000, 8000, 10000)}
N_PERM = 200                  # random gene orderings for the ladder
# Subset table (`subsets`): gene subsets holding this many sites each, every one scored
# on its own at a false-call budget of SUBSET_BUDGET x its own site count.
SUBSET_BUDGET = 1.0
N_GRID_SUB = 800              # finer threshold grid: subset budgets are small
# Which site set the scan is laid out over. `--dataset` names the positives/meta pair
# (`<dataset>_positives.tsv`, `<dataset>_meta.tsv`), and the scan's own files and result
# CSVs are tagged with it. The KSHV set keeps the untagged names the committed results
# were written under, so adding a dataset cannot move an existing output.
DATASET = "kshv_hyb_min2"
DEFAULT_DATASET = "kshv_hyb_min2"


def min2_pos() -> Path:
    return D / f"{DATASET}_positives.tsv"


def min2_meta() -> Path:
    return D / f"{DATASET}_meta.tsv"


def tag(arm: str) -> str:
    """Directory and result-file name for one (dataset, arm)."""
    return arm if DATASET == DEFAULT_DATASET else f"{DATASET}_{arm}"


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
    eval_viral.WORKERS = WORKERS      # parallel only for the miRBench competitors
    return eval_viral.predict(name, df).astype(np.float32)


# ----------------------------------------------------------------------- build
def mirna_table() -> pd.DataFrame:
    """The dataset's viral miRNAs with their mature sequences, from the positives table."""
    p = pd.read_csv(min2_pos(), sep="\t")
    m = pd.read_csv(min2_meta(), sep="\t")
    if len(p) != len(m):
        sys.exit("positives and meta are not row-aligned -- rebuild them")
    t = pd.DataFrame({"mirna_name": m.mirna_name, "seq": p.noncodingRNA}).drop_duplicates()
    if t.mirna_name.duplicated().any():
        sys.exit("a miRNA name maps to more than one sequence")
    return t.sort_values("mirna_name").reset_index(drop=True)


def space_key(arm: str) -> str:
    """Fingerprint of everything that fixes this arm's row order.

    ``iter_chunks`` walks (genes x intervals x miRNAs) at a fixed step, so the row a
    score sits at is determined by the scan space, the miRNA list *and their sequences*,
    and the window length -- and by nothing else. A cached score vector is attached to
    those rows by position alone, so it is reusable only against the identical space.
    ``cmd_predict`` used to skip on file existence, which would have reused an 11-hour
    scan against a rebuilt space without a word; the space does reproduce byte-for-byte
    today, which is luck, not a guarantee.
    """
    z = np.load(OUTD / tag(arm) / "space.npz", allow_pickle=False)
    mt = mirna_table()
    parts = [tag(arm), WIN, int(z["step"]), int(z["bp"])]
    for k in ("genes", "chrom", "strand", "mirnas"):
        parts.append(b"\0".join(str(v).encode() for v in z[k]))
    parts.append(z["ivs"].astype(np.int64).tobytes())
    parts.append(b"\0".join(f"{n}={s}".encode()
                            for n, s in mt.itertuples(index=False)))
    return cachekey.parts_key(parts, "froc-space")


def require_space(arm: str) -> str:
    """The arm's fingerprint, refusing to proceed if ``build`` has not been re-run since
    this check was added -- the space's own sidecar is written by ``build``."""
    sp = OUTD / tag(arm) / "space.npz"
    if not sp.exists():
        sys.exit(f"no scan space for arm {arm}: run `froc_scan.py build --arm {arm}`")
    key = space_key(arm)
    st = cachekey.state(sp, key)
    if st == "stale":
        sys.exit(f"arm {arm}: space.npz no longer matches its own fingerprint -- it was "
                 f"edited or truncated after `build`; re-run build")
    if st == "unkeyed":
        cachekey.write(sp, key)        # self-describing: the key is derived from the file
    return key


def cmd_build(arm: str, step: int) -> None:
    T = Transcripts()
    meta = pd.read_csv(min2_meta(), sep="\t")
    space, pos = scan_space(arm, meta, T)
    mt = mirna_table()
    mirnas = [m for m in mt.mirna_name if m in set(pos.mirna_name)]
    genes, gi, ivi, mi, lo, n, off = groups_of(space, len(mirnas), step)
    bp = sum(e - s for _, _, ivs in space.values() for s, e in ivs)
    out = OUTD / tag(arm)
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
    # Written after the space, so every cached score can be checked against the space it
    # was computed from rather than against the fact that a file exists.
    cachekey.write(out / "space.npz", space_key(arm))
    print(f"arm {arm}: {len(space):,} genes  {bp:,} bp  {len(mirnas)} miRNAs  "
          f"{len(pos):,} positives  {off[-1]:,} rows at step {step}")
    print(f"  -> {out}")


def load_space(arm: str):
    z = np.load(OUTD / tag(arm) / "space.npz", allow_pickle=False)
    genes = [str(g) for g in z["genes"]]
    chrom = {g: str(c) for g, c in zip(genes, z["chrom"])}
    strand = {g: str(s) for g, s in zip(genes, z["strand"])}
    ivs = collections.defaultdict(list)
    for a, s, e in z["ivs"]:
        ivs[genes[a]].append((int(s), int(e)))
    space = {g: (chrom[g], strand[g], ivs[g]) for g in genes}
    return space, [str(m) for m in z["mirnas"]], int(z["step"]), int(z["bp"])


def tx_candidates(arm: str, T) -> dict[str, list]:
    """Per gene, the transcripts whose 3'UTR contributed intervals to the scan space.

    ``scan_space`` unions the 3'UTR spans of **every** transcript of a gene that appears
    in the metadata, so a gene has no single transcript to splice along. A window centre
    is therefore placed in the first of the gene's transcripts (sorted, for
    determinism) that can hold it; one that no transcript can place -- an intron of all
    of them, or too near every end to supply 275 nt either side -- is reported unplaced
    rather than guessed at.
    """
    meta = pd.read_csv(min2_meta(), sep="\t")
    sub_ = meta if arm == "all" else meta[meta.gene_location == "3UTR"]
    out: dict[str, list] = {}
    for tid, g in sub_[["transcript_id", "gene_id"]].drop_duplicates().itertuples(index=False):
        k = str(tid).split(".")[0]
        if k in T.tx:
            out.setdefault(str(g), []).append((k, T.tx[k]))
    return {g: [tx for _, tx in sorted(v)] for g, v in out.items()}


def iter_chunks(arm: str, chunk: int = CHUNK, win: int = WIN,
                spliced: bool = False):
    """Yield DataFrame[gene, noncodingRNA] chunks walking the planned row order.

    Sequence is cut exactly as ``build_windows.cut`` cuts a positive: 50 nt of hg38
    centred on the position, reverse-complemented on the minus strand. Windows running
    off a contig or containing a non-ACGT base are still emitted, so the row order stays
    a pure function of (space, mirnas, step); ``predict`` marks them invalid instead.
    One fetch per interval, then slicing --- a seek per window would dominate runtime.

    ``spliced=True`` takes the same ``win`` nt from the **mature transcript** instead of
    the genome, for a model trained on spliced sequence. The row order is unchanged --
    the centres and their order are the scan space's, not the sequence's -- so a spliced
    score vector is still read against this arm's positives and validity mask. Centres
    no transcript can place are emitted as all-N with ``placed=False``, never dropped and
    never back-filled from the genome: dropping would shift every row after it, and a
    genomic fallback would quietly re-introduce exactly the sequence the spliced arm
    exists to remove.

    ``win`` wider than 50 nt cuts the *same centres* with more flank, for a model whose
    input is longer. The row order is a pure function of (space, mirnas, step) and does
    not depend on it, so the two passes are interchangeable row for row -- which is what
    lets a wider-window score vector be read against this arm's positives and its 50-nt
    validity mask. A wider cut can run off a contig end where the 50-nt cut does not;
    past the end it is padded with N, because a short row would shift every row after
    it. The 50-nt pass is left exactly as it was: it emits the short window and lets
    ``predict`` mark it invalid.
    """
    space, mirnas, step, _ = load_space(arm)
    seqs = {m: s for m, s in mirna_table().itertuples(index=False)}
    fa = Fasta()
    cand = tx_candidates(arm, Transcripts()) if spliced else {}
    bs, bm, bp_ = [], [], []
    for g in sorted(space):
        c, strd, ivs = space[g]
        minus = strd == "-"
        for s, e in ivs:
            cs = list(range(s, e, step))
            if not cs:
                continue
            cut, placed = [], []
            if spliced:
                for p in cs:
                    w = None
                    for tx in cand.get(g, ()):
                        w = tx.spliced(fa, win, p)
                        if w is not None:
                            break
                    placed.append(w is not None)
                    cut.append(w if w is not None else "N" * win)
            else:
                block = fa.fetch(c, s - win, e + win)
                base = s - win
                for p in cs:
                    # a > 0 always: the fetched margin equals the window length.
                    a = p - win // 2 - base
                    w = block[a:a + win]
                    if win != WIN and len(w) < win:
                        w = w + "N" * (win - len(w))
                    cut.append(revcomp(w) if minus else w)
                placed = [True] * len(cut)
            for mir in mirnas:
                bs += cut
                bm += [seqs[mir]] * len(cut)
                bp_ += placed
                if len(bs) >= chunk:
                    yield pd.DataFrame({"gene": bs, "noncodingRNA": bm, "placed": bp_})
                    bs, bm, bp_ = [], [], []
    if bs:
        yield pd.DataFrame({"gene": bs, "noncodingRNA": bm, "placed": bp_})
    fa.close()


def cmd_predict(arm: str, names: list[str]) -> None:
    out = OUTD / tag(arm)
    key = require_space(arm)
    todo = []
    for n in names:
        st = cachekey.state(out / f"scores_{n}.npy", key)
        if st == "fresh":
            print(f"  {n}: cached")
            continue
        if st != "absent":
            print(f"  {n}: cache {st} -- rescoring")
        todo.append(n)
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
        f = out / f"scores_{n}.npy"
        cachekey.drop(f)                   # never a fingerprint without its array
        np.save(f, np.concatenate(acc[n]))
        cachekey.write(f, key)
    # valid.npy is a mask over the same rows, so it is as space-specific as the scores:
    # existence was the wrong test for it too.
    v = out / "valid.npy"
    if cachekey.state(v, key) != "fresh":
        cachekey.drop(v)
        np.save(v, np.concatenate(valid))
        cachekey.write(v, key)
    print(f"scored {rows:,} rows for {', '.join(todo)} -> {out}")


# ----------------------------------------------------------------------- score
def index_arm(arm: str):
    """Row blocks, per-row centre, and each positive's overlapping row indices."""
    space, mirnas, step, bp = load_space(arm)
    genes, gi, ivi, mi, lo, n, off = groups_of(space, len(mirnas), step)
    gidx = {g: a for a, g in enumerate(genes)}
    # Row block lookup: (gene index, interval index, miRNA index) -> block number.
    blk = {(int(a), int(b), int(c)): k for k, (a, b, c) in enumerate(zip(gi, ivi, mi))}
    pos = pd.read_csv(OUTD / tag(arm) / "positives.tsv", sep="\t")
    midx = {m: i for i, m in enumerate(mirnas)}
    ivs_of = {g: space[g][2] for g in genes}
    # build_windows.py reads the site table one-based inclusive and cuts [mid-25, mid+25)
    # in 0-based coordinates, so a window centred at p spans [p-25, p+25) and overlaps
    # the MRE span [a, b) by min(p+25, b) - max(p-25, a). Requiring overlap >= min(20, b-a)
    # holds iff a + need - 25 <= p <= b + 25 - need: footprints longer than 50 nt (whose
    # embedded ~7-22 nt target site still fits inside a 50-nt window) are kept rather than
    # dropped, while 1-nt edge grazes are excluded.
    pos_rows, keep = [], []
    half = WIN // 2
    for r in pos.itertuples(index=False):
        if r.mirna_name not in midx or r.gene_id not in gidx:
            continue
        m = midx[r.mirna_name]
        a, b = int(r.mre_start) - 1, int(r.mre_end)
        need = min(MIN_OVERLAP, b - a)
        c_lo, c_hi = a + need - half, b + half - need
        hit = []
        for j, (s, e) in enumerate(ivs_of[r.gene_id]):
            k = blk.get((gidx[r.gene_id], j, m))
            if k is None:
                continue
            cs = np.arange(s, e, step)
            sel = np.where((cs >= c_lo) & (cs <= c_hi))[0]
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
             is_pos: np.ndarray, pos_rows: list[np.ndarray],
             pos_max: np.ndarray | None = None):
    """(false-call runs, per-positive found flags, passing windows, all calls) at *thr*.

    Fully vectorised: a run begins at a passing row that is either preceded by a
    non-passing row or is the first row of its block. ``reduceat`` between consecutive
    run starts then asks whether each run touches a positive row --- trailing
    non-passing rows in the span contribute 0 because the operand is masked by
    ``passing``.

    ``len(starts)`` is every call the threshold makes, hit or miss, which is the x axis
    of a yield plot. It used to be computed here and dropped, so the yield table had to
    be recounted by a separate script -- and a predictor nobody remembered to re-run
    silently stayed missing from it. It is returned instead, at no cost.
    """
    idx = np.flatnonzero(s >= thr)
    if len(idx) == 0:
        return 0, np.zeros(len(pos_rows), dtype=bool), 0, 0
    is_start = np.empty(len(idx), dtype=bool)
    is_start[0] = True
    is_start[1:] = (idx[1:] != idx[:-1] + 1) | blk_start[idx[1:]]
    run_pos = np.flatnonzero(is_start)
    hit_run = np.maximum.reduceat(is_pos[idx].astype(np.int8), run_pos) > 0
    fc = int((~hit_run).sum())
    if pos_max is not None:
        found = pos_max >= thr
    else:
        p = s >= thr
        found = np.array([bool(p[r].any()) for r in pos_rows])
    return fc, found, int(len(idx)), len(run_pos)


def sweep(s, blk_start, is_pos, pos_rows, n_grid=N_GRID):
    """The FROC curve: (threshold, false calls, recall, found flags, call rate, calls).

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
    pos_max = np.array([float(s[r].max()) for r in pos_rows], dtype=np.float64)
    for thr in qs[::-1]:
        fc, found, n_pass, calls = evaluate(s, float(thr), blk_start, is_pos, pos_rows,
                                            pos_max=pos_max)
        rows.append((float(thr), fc, float(found.mean()), found,
                     n_pass / max(n_valid, 1), calls))
    return rows


def cmd_score(arm: str, names: list[str] | None) -> None:
    out = OUTD / tag(arm)
    key = require_space(arm)
    ix = index_arm(arm)
    vf = out / "valid.npy"
    if cachekey.state(vf, key) != "fresh":
        sys.exit(f"arm {arm}: valid.npy is {cachekey.state(vf, key)} for this space -- "
                 f"re-run `predict`, or `adopt` if the scores predate the fingerprints")
    valid = np.load(vf)
    mb = ix["bp"] / 1e6
    n_mir = len(ix["mirnas"])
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
    curves, recs, yields = [], [], []
    for n in have:
        sf = out / f"scores_{n}.npy"
        st = cachekey.state(sf, key)
        if st != "fresh":
            print(f"  SKIP {n}: cache {st} for this scan space"
                  f"{' -- run `adopt` or re-run predict' if st == 'unkeyed' else ''}")
            continue
        s = np.load(sf)
        s = np.where(valid & np.isfinite(s), s, -np.inf)
        pts = sweep(s, blk_start, is_pos, pos_rows)
        for thr, fc, rec, _, cr, calls in pts:
            hit = int(round(rec * P))
            curves.append(dict(arm=arm, predictor=n, threshold=thr, false_calls=fc,
                               false_calls_per_mb=fc / mb, fp_per_positive=fc / P,
                               call_rate=cr, recall=rec, found=hit,
                               precision=hit / (hit + fc) if hit + fc else 0.0,
                               fp_per_hit=fc / hit if hit else float("nan")))
            # The yield table, written here rather than recounted afterwards. `found` is
            # observed sites and `calls` is merged runs, so `found + false_calls` is not
            # `calls`: one run can cover several sites. Keeping the two apart is the
            # whole point of the column -- see src/viral/froc_yield.py.
            yields.append(dict(arm=arm, predictor=n, threshold=thr, calls=calls,
                               calls_per_mirna=calls / n_mir, false_calls=fc, found=hit,
                               positives=P, recall=hit / P,
                               sites_per_call=hit / calls if calls else float("nan")))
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
            thr, fc, rec, found, cr, calls = max(ok, key=lambda t: t[2])
            ff = out / f"found_{n}_{r:g}.npy"
            cachekey.drop(ff)
            np.save(ff, found)
            # found_* is indexed by positive, and which positives exist is itself a
            # function of the space, so the ladder must not mix rungs across builds.
            cachekey.write(ff, key)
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
    pd.DataFrame(curves).to_csv(ROOT / "results" / f"viral_froc_curve_{tag(arm)}.csv",
                                index=False)
    pd.DataFrame(recs).to_csv(ROOT / "results" / f"viral_froc_{tag(arm)}.csv", index=False)
    pd.DataFrame(yields).to_csv(ROOT / "results" / f"viral_froc_yield_{tag(arm)}.csv",
                                index=False)
    print(f"\n-> results/viral_froc_{tag(arm)}.csv  +  viral_froc_curve_{tag(arm)}.csv"
          f"  +  viral_froc_yield_{tag(arm)}.csv")


# ---------------------------------------------------------------------- ladder
def cmd_ladder(arm: str, names: list[str] | None) -> None:
    """Positives recovered at each rung, averaged over random gene orderings.

    Scanning more genes exposes more positives; the rungs ask how many of the first
    N exposed each model had found. Because the scan is order-independent, the ordering
    is permuted cheaply --- so each rung gets a mean and a spread instead of resting on
    one arbitrary draw.
    """
    out = OUTD / tag(arm)
    key = require_space(arm)
    ix = index_arm(arm)
    genes = ix["genes"]
    pg = ix["pos_gene"]            # gene index per kept positive, aligned with pos_rows
    # Predictor names may themselves contain underscores (TargetScanCnn_McGeary2019),
    # so strip the "found_" prefix and the trailing "_<ratio>" instead of splitting on
    # "_" -- that took the first field only, then silently `continue`d past the
    # predictor because found_TargetScanCnn_0.1.npy does not exist.
    have = names or sorted({p.stem[len("found_"):].rsplit("_", 1)[0]
                            for p in out.glob("found_*.npy")})
    # A dataset smaller than the first rung (EBV Akata has 124 positives) has no ladder to
    # climb. Saying so beats writing an empty CSV that reads as a failed run.
    rungs = [r for r in LADDERS[arm] if r <= len(pg)]
    if not rungs:
        print(f"arm {tag(arm)}: {len(pg):,} positives is below the smallest rung "
              f"({min(LADDERS[arm]):,}) -- no ladder for this dataset")
        return
    recs = []
    rng = np.random.default_rng(0)
    perms = [rng.permutation(len(genes)) for _ in range(N_PERM)]
    for n in have:
        for b in FP_RATIOS:
            f = out / f"found_{n}_{b:g}.npy"
            st = cachekey.state(f, key)
            if st == "absent":
                continue
            if st != "fresh":
                print(f"  SKIP {n} @ {b:g}x: cache {st} for this scan space "
                      f"-- re-run `score`")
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
    df.to_csv(ROOT / "results" / f"viral_froc_ladder_{tag(arm)}.csv", index=False)
    for b in FP_RATIOS:
        d = df[df.fp_ratio == b]
        if d.empty:
            continue
        print(f"\n=== {arm}, false calls = {b:g}x positives ===")
        print(d.pivot_table(index="predictor", columns="rung",
                            values="found_mean").round(1).to_string())
    print(f"\n-> results/viral_froc_ladder_{tag(arm)}.csv")



# --------------------------------------------------------------------- subsets
def per_gene_curve(s, thrs, blk_start, is_pos, pos_rows, row_gene, n_genes):
    """Per threshold: false-call runs and passing rows per gene, and found flag per positive.

    A run never crosses a block and a block belongs to one gene, so false calls are
    additive over genes and any gene subset's curve is a sum of these columns.
    """
    fc = np.zeros((len(thrs), n_genes), dtype=np.int64)
    npass = np.zeros((len(thrs), n_genes), dtype=np.int64)
    pos_max = np.array([float(s[r].max()) for r in pos_rows], dtype=np.float64)
    found = pos_max[None, :] >= np.asarray(thrs, dtype=np.float64)[:, None]
    for i, thr in enumerate(thrs):
        idx = np.flatnonzero(s >= thr)
        if len(idx) == 0:
            continue
        is_start = np.empty(len(idx), dtype=bool)
        is_start[0] = True
        is_start[1:] = (idx[1:] != idx[:-1] + 1) | blk_start[idx[1:]]
        run_pos = np.flatnonzero(is_start)
        hit_run = np.maximum.reduceat(is_pos[idx].astype(np.int8), run_pos) > 0
        fc[i] = np.bincount(row_gene[idx[run_pos[~hit_run]]], minlength=n_genes)
        npass[i] = np.bincount(row_gene[idx], minlength=n_genes)
    return fc, npass, found


def cmd_subsets(arm: str, names: list[str] | None) -> None:
    """Recall and precision on gene subsets holding 500, 1000, ... sites.

    Genes are taken in a random order until the subset holds at least N positives (whole
    genes, so a subset's false calls are all its own); the subset is then scored exactly as
    the full scan is: each model's threshold is re-picked *inside the subset* as the best
    recall with false calls <= SUBSET_BUDGET x the subset's own positives and at most
    MAX_CALL_RATE of the subset's windows called (the ceiling rules out the blanket-run
    points; see `cmd_score`). Repeated over N_PERM orderings; mean and spread reported.
    """
    out = OUTD / tag(arm)
    key = require_space(arm)
    ix = index_arm(arm)
    vf = out / "valid.npy"
    if cachekey.state(vf, key) != "fresh":
        sys.exit(f"arm {arm}: valid.npy is not fresh for this space -- re-run `predict`")
    valid = np.load(vf)
    pos_rows, pg = ix["pos_rows"], ix["pos_gene"]
    P, G = len(pos_rows), len(ix["genes"])
    is_pos = np.zeros(ix["n_rows"], dtype=bool)
    for r in pos_rows:
        is_pos[r] = True
    blk_start = np.zeros(ix["n_rows"], dtype=bool)
    blk_start[ix["off"][:-1]] = True
    row_gene = np.repeat(np.asarray(ix["gi"], dtype=np.int64), np.diff(ix["off"]))
    valid_g = np.bincount(row_gene[valid], minlength=G)
    pos_per_gene = np.bincount(pg, minlength=G)
    rungs = [r for r in LADDERS[arm] if r <= P]
    # As in `ladder`: a dataset below the smallest rung has no subsets to cut, and an
    # empty frame here used to raise on `df.rung` rather than say so.
    if not rungs:
        print(f"arm {tag(arm)}: {P:,} positives is below the smallest subset size "
              f"({min(LADDERS[arm]):,}) -- no subset table for this dataset")
        return
    rng = np.random.default_rng(0)
    subsets = {r: [] for r in rungs}          # gene masks, shared by every model
    for _ in range(N_PERM):
        order = rng.permutation(G)
        cum = np.cumsum(pos_per_gene[order])
        for r in rungs:
            k = int(np.searchsorted(cum, r)) + 1
            m = np.zeros(G, dtype=bool)
            m[order[:k]] = True
            subsets[r].append(m)
    have = names or sorted(p.name[len("scores_"):-len(".npy")]
                           for p in out.glob("scores_*.npy"))
    recs = []
    for n in have:
        sf = out / f"scores_{n}.npy"
        st = cachekey.state(sf, key)
        if st != "fresh":
            print(f"  SKIP {n}: cache {st} for this scan space")
            continue
        s = np.load(sf)
        s = np.where(valid & np.isfinite(s), s, -np.inf)
        fin = s[np.isfinite(s)]
        lv = np.concatenate([np.linspace(0.0, 1.0, N_GRID_SUB // 3),
                             1.0 - np.logspace(-7.0, -0.3, N_GRID_SUB)])
        thrs = np.unique(np.quantile(fin, np.clip(lv, 0.0, 1.0)))
        thrs = thrs[thrs > fin.min()][::-1]
        fc, npass, found = per_gene_curve(s, thrs, blk_start, is_pos, pos_rows,
                                          row_gene, G)
        for r in rungs:
            rows = []
            for m in subsets[r]:
                pm = m[pg]
                Pm = int(pm.sum())
                fcm = fc[:, m].sum(1)
                hit = found[:, pm].sum(1)
                cr = npass[:, m].sum(1) / max(int(valid_g[m].sum()), 1)
                ok = np.where((fcm <= SUBSET_BUDGET * Pm) & (cr <= MAX_CALL_RATE))[0]
                i = ok[np.argmax(hit[ok])] if len(ok) else int(np.argmin(fcm))
                h, f = int(hit[i]), int(fcm[i])
                rows.append((Pm, h / Pm, h / (h + f) if h + f else 0.0, f, h))
            v = np.array(rows, dtype=float)
            recs.append(dict(arm=arm, predictor=n, rung=r, budget=SUBSET_BUDGET,
                             positives_mean=v[:, 0].mean(),
                             recall=v[:, 1].mean(), recall_sd=v[:, 1].std(),
                             recall_lo=np.percentile(v[:, 1], 2.5),
                             recall_hi=np.percentile(v[:, 1], 97.5),
                             precision=v[:, 2].mean(), precision_sd=v[:, 2].std(),
                             precision_lo=np.percentile(v[:, 2], 2.5),
                             precision_hi=np.percentile(v[:, 2], 97.5),
                             found_mean=v[:, 4].mean(), found_sd=v[:, 4].std(),
                             false_calls_mean=v[:, 3].mean(),
                             false_calls_sd=v[:, 3].std()))
            print(f"  {n:14} sites~{r:>5}  recall={v[:,1].mean():.4f}+-{v[:,1].std():.4f}"
                  f"  prec={v[:,2].mean():.4f}+-{v[:,2].std():.4f}", flush=True)
    df = pd.DataFrame(recs)
    df.to_csv(ROOT / "results" / f"viral_froc_subsets_{tag(arm)}.csv", index=False)
    md = ROOT / "results" / "viral" / f"froc_subsets_{tag(arm)}.md"
    md.write_text(subsets_markdown(df, arm, P))
    print(f"\n-> results/viral_froc_subsets_{tag(arm)}.csv  +  {md.relative_to(ROOT)}")


def subsets_markdown(df: pd.DataFrame, arm: str, total: int) -> str:
    """The two subset tables (rates, then absolute counts) as a markdown page."""
    rungs = sorted(df.rung.unique())
    first = ["MRESeeker", "TargetScanCnn_McGeary2019", "Seed6mer", "Random"]
    preds = [n for n in first if n in set(df.predictor)] + \
        sorted(set(df.predictor) - set(first))
    short = {"TargetScanCnn_McGeary2019": "TargetScanCnn"}
    hdr = " | ".join(f"~{r:,} sites" for r in rungs)

    def pct(m, s):
        return f"{100 * m:.2f}±{100 * s:.2f}%"

    def table(cell, corner):
        out = [f"| {corner} | {hdr} |", "| --- |" + " ---: |" * len(rungs)]
        for n in preds:
            d = df[df.predictor == n].set_index("rung")
            out.append(f"| {short.get(n, n)} | " + " | ".join(cell(d.loc[r]) for r in rungs) + " |")
        return "\n".join(out)

    b = df.budget.iloc[0]
    rate = table(lambda r: f"{pct(r.recall, r.recall_sd)} / "
                           f"{pct(r.precision, r.precision_sd)}",
                 f"recall / precision, ≤{b:g}×sites")
    count = table(lambda r: f"{r.found_mean:,.1f}±{r.found_sd:,.1f} / "
                            f"{r.false_calls_mean:,.1f}±{r.false_calls_sd:,.1f}",
                  f"true / false positives, ≤{b:g}×sites")
    sites = " · ".join(f"~{r:,}: {df[df.rung == r].positives_mean.iloc[0]:,.1f}"
                       for r in rungs)
    return f"""# Free-response scan on gene subsets ({arm} arm)

Generated by `src/viral/froc_scan.py subsets --arm {arm} --dataset {DATASET}`; numbers
from `results/viral_froc_subsets_{tag(arm)}.csv`. Do not edit by hand.

Genes are taken in random order until the subset holds at least N sites (whole genes, so
slightly more than N). Each subset is scored on its own: every model's threshold is
re-picked inside the subset as its best recall with false calls ≤{b:g}× the subset's own
sites and at most {MAX_CALL_RATE:.0%} of the subset's windows called. Mean ± SD over
{N_PERM} random gene orderings. Mean sites actually held per subset: {sites}.

The subsets are drawn from the same {total:,} positives, so they overlap, increasingly
so as N grows: the ~{max(rungs):,} column is ~{max(rungs) / total:.0%} of all positives and is
essentially the full scan, and the narrowing SDs reflect that overlap as much as the
larger sample. Only the smaller columns say much about sample-to-sample variability.

## Recall and precision

{rate}

## Absolute counts

True positives are sites found (a site counts once, however many of its overlapping
windows pass); false positives are detections (merged runs of passing windows) that touch
no site. Total positive predictions = true + false. The false-positive count is capped by
construction at ≤{b:g}× the subset's sites, so it sits near that ceiling for every model
that can spend the whole budget. Seed6mer cannot: its integer thresholds jump past the
budget. When several thresholds give the same recall the cheapest one (fewest false
calls) is taken, which is why Random -- usually finding 0-2 sites at any admissible
threshold -- has a low and very variable false-positive count at the small sizes.

{count}
"""

# ----------------------------------------------------------------------- adopt
def cmd_adopt(arm: str, dry: bool = False) -> None:
    """Key this arm's cached arrays to the current scan space without rescoring it.

    The assertion -- unverifiable here -- is that the arrays were produced from the space
    now on disk. For this arm it is testable by hand and was tested: rebuilding the space
    reproduced all seven ``space.npz`` arrays and ``positives.tsv`` byte for byte. The
    alternative is 11.5 h of rescoring, which is why adoption exists at all.

    Lengths are checked, since they are the one thing that can be: a score vector must
    have one entry per planned row, and a ``found_*`` vector one per mapped positive.
    """
    out = OUTD / tag(arm)
    key = require_space(arm)
    ix = index_arm(arm)
    want = {"scores": ix["n_rows"], "valid": ix["n_rows"],
            "found": len(ix["pos_rows"])}
    print(f"adopt: arm {arm}, {ix['n_rows']:,} planned rows, "
          f"{len(ix['pos_rows']):,} mapped positives."
          f"{'  (dry run)' if dry else ''}\n")
    keyed = refused = already = 0
    for f in sorted(list(out.glob("scores_*.npy")) + list(out.glob("found_*.npy"))
                    + [out / "valid.npy"]):
        if not f.exists():
            continue
        st = cachekey.state(f, key)
        if st == "fresh":
            already += 1
            continue
        n, exp = len(np.load(f)), want[f.name.split("_")[0].replace(".npy", "")]
        if st == "stale" or n != exp:
            why = "fingerprint differs" if st == "stale" else f"{n:,} vs {exp:,} rows"
            print(f"  REFUSED {f.name:44} {why}")
            refused += 1
            continue
        if not dry:
            cachekey.write(f, key)
        print(f"  keyed   {f.name:44} n={n:,}")
        keyed += 1
    print(f"\nkeyed {keyed}, already keyed {already}, refused {refused}")
    if refused:
        print("A refused array cannot be salvaged: delete it and re-run `predict`.")
    elif keyed and not dry:
        print("Re-run `score` and `ladder`: they should reproduce the three "
              "results/viral_froc_*.csv tables exactly, which is the check.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["build", "predict", "score", "ladder", "subsets", "adopt"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--arm", default="utr3", choices=["utr3", "all"])
    ap.add_argument("--step", type=int, default=STEP)
    ap.add_argument("--workers", type=int, default=0,
                    help="Worker processes for the miRBench competitors. 0 = serial. "
                         "~56 is the plateau on this machine: 102 -> ~2000 rows/s for "
                         "TargetScanCnn, which is 4.4 days -> 7.5 h on the SNU719 arm.")
    ap.add_argument("--dataset", default=DEFAULT_DATASET,
                    help="Site set the scan is laid out over: reads "
                         "data/viral/<dataset>_{positives,meta}.tsv. The default is the "
                         "KSHV qCLASH set the committed results use; the EBV CLASH sets "
                         "are ebv_snu719_min2 and ebv_akata_min2.")
    ap.add_argument("--dry-run", action="store_true",
                    help="adopt: report what would be keyed, change nothing")
    a = ap.parse_args()
    global DATASET, WORKERS                                         # noqa: PLW0603
    DATASET = a.dataset
    WORKERS = a.workers
    for f in (min2_pos(), min2_meta()):
        if not f.exists():
            sys.exit(f"no such site set: {f}")
    if a.cmd == "build":
        cmd_build(a.arm, a.step)
    elif a.cmd == "predict":
        cmd_predict(a.arm, a.names or ["MRESeeker", "Seed6mer", "Random"])
    elif a.cmd == "score":
        cmd_score(a.arm, a.names or None)
    elif a.cmd == "adopt":
        cmd_adopt(a.arm, a.dry_run)
    elif a.cmd == "subsets":
        cmd_subsets(a.arm, a.names or None)
    else:
        cmd_ladder(a.arm, a.names or None)


if __name__ == "__main__":
    main()
