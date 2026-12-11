#!/usr/bin/env python3
"""Score the 550-nt 3'UTR-context model ``ctxFar`` on the viral twin sets.

**Exploratory: this arm is not reported.** Its results were dropped from
``results/viral/README.md`` and ``src/viral/README.md``, and ``results/viral_ctx550.csv``
is no longer a tracked, pinned output -- the script is kept so the arm can be re-run,
not because any published number depends on it.

``ctxFar`` is not this repository's model. It is the context arm from the main
checkout's ``src/utr_context/`` (anchored readout over the labelled 50-nt window, plus a
content-free kernel context branch that may only read sequence **beyond +/-120 nt**:
``readout=anchored win_len=50 ctx_mode=kernel ctx_heads=4 ctx_min_d=120``, 550-nt input).
Its checkpoint and its model code therefore live outside this tree and are addressed by
environment variable; the paths are printed with every run, and the ``model_args``
recorded inside the checkpoint are printed too, so the thing that was scored is on the
record rather than implied.

    MRESEEKER_CTXFAR     checkpoint  (default: the main checkout's cnn_checkpoints/)
    MRESEEKER_CTX_CODE   directory holding cnn_branches_mreseeker.py with ctx support
    MRESEEKER_CTX_CALIB  ctx550 manakov_test table, for the calibrated thresholds

Why it needs its own script rather than a line in ``eval_viral.py``: every predictor
there reads the set's 50-nt ``gene`` column, and this one reads 550 nt. The context has to
be cut afresh, which means a parallel row-aligned table per set -- and a separate
calibration table, because operating points have to be calibrated in the input format the
model actually consumes.

**Domain.** ctxFar was trained only on rows whose window ``build_utr.py`` placed in the
3'UTR of a MANE-Select transcript, with spliced-UTR context. Viral qCLASH sites are
overwhelmingly CDS (roughly 25:1 over 3'UTR here), so the ``region_3UTR`` stratum is the
only in-domain read in this table and everything else is extrapolation. That is worth
measuring -- it is the same question the rest of the folder asks of MRESeeker -- but a
headline taken from the ``all`` stratum would be a headline about out-of-domain
behaviour. Both are reported, and the stratum is a column.

**Context provenance.** For the genomic sets the 550 nt is cut from hg38 around the same
midpoint, with the same cutter and the same strand convention ``build_windows.cut`` uses
for the 50-mer, so it carries introns and exon junctions exactly as the 50-nt windows in
this folder do (R5 in ``results/viral/README.md``). For the ``*_spliced`` sets it is cut
from the mature transcript with ``Transcripts.spliced``, which is the closer match to the
model's training input and is the comparison that isolates the splicing. Rows whose
context cannot be placed are dropped **in pairs**, never singly: the sets are read back
positionally as ``[positives; negatives]`` and dropping one member would re-pair every
later positive with someone else's twin.

**Row alignment is proved, not assumed.** The twin set on disk carries no coordinates, so
the context is cut from ``*_positives.tsv`` / ``*_meta.tsv`` through the same
``twin_negatives`` assignment that built the set. Every emitted row is then checked:
``gene_ctx[250:300]`` must equal that row's own ``gene``. A strand, offset or
pair-assignment error cannot survive that check, which is why it is an assertion rather
than a printed rate. The ``row`` column indexes ``eval_viral.load(set)``, which is how the
other predictors' cached arrays are restricted to exactly these rows -- so every
comparison in the output table is paired.

    python3 src/viral/ctx_eval.py build                 # cut the context (needs hg38 + GTF)
    python3 src/viral/ctx_eval.py predict               # ctxFar, GPU if available
    python3 src/viral/ctx_eval.py score                 # results/viral_ctx550.csv

Metrics are the ones ``eval_viral.py score`` reports, computed by the same functions: APS,
AUROC, twin AUC with its bootstrap CI and exact binomial p, and recall at 0.5 / 0.7 / each
predictor's own Youden point / its 10%-FPR point. The ``calibration`` column names which
held-out human table a predictor's thresholds came from, because ctxFar's cannot come from
the same one.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
# Read before cnn_branches_mreseeker is imported: MRE_LEN is a module constant there, and
# a 550-nt checkpoint refuses to load under any other value (it records its own mre_len).
CTX_LEN = 550
os.environ.setdefault("MRESEEKER_MRE_LEN", str(CTX_LEN))

import cachekey                                 # noqa: E402
import eval_viral as EV                         # noqa: E402
from build_windows import cut                   # noqa: E402
from genome import Fasta                        # noqa: E402
from make_negatives import twin_negatives       # noqa: E402
from transcripts import Transcripts             # noqa: E402

ROOT = _HERE.parent.parent
D = ROOT / "data" / "viral"
OUTD = D / "ctx550"
OUT = ROOT / "results" / "viral_ctx550.csv"
WIN = 50
HALF = (CTX_LEN - WIN) // 2            # the 50-nt window sits at this offset, both strands
MODEL = "ctxFar"
CKPT = Path(os.environ.get(
    "MRESEEKER_CTXFAR",
    "/mnt/raid1/rafail/mreseeker/cnn_checkpoints/3utr_context_550/cnn_ctxFar.pt"))
CODE = Path(os.environ.get("MRESEEKER_CTX_CODE",
                           "/mnt/raid1/rafail/mreseeker/src/training/cnn"))
CALIB = Path(os.environ.get(
    "MRESEEKER_CTX_CALIB",
    "/mnt/raid1/rafail/mreseeker/data/utr_context/ctx550/manakov_test.tsv.gz"))
CALIB_N = EV.CALIB_N                   # same budget as the 50-nt calibration
SETS = [s for s in EV.SETS if s.endswith("_twin")]
COLS = ["row", "gene", "gene_ctx", "noncodingRNA", "label"]


# ----------------------------------------------------------------------- build
def _context(prefix: str, meta: pd.DataFrame, fa: Fasta, T) -> list[str | None]:
    """One 550-nt context per metadata row: genomic, or spliced for a spliced set."""
    spliced = "_spliced" in prefix
    out: list[str | None] = []
    for r in meta.itertuples(index=False):
        lo, hi = int(r.mre_start) - 1, int(r.mre_end)
        if spliced:
            t = T.get(str(r.transcript_id))
            out.append(None if t is None else t.spliced(fa, CTX_LEN, (lo + hi) // 2))
        else:
            # ("Minus", "-"): the site tables carry both spellings, and build_windows.py
            # and spliced_windows.py both test for the pair. Testing only "-" silently
            # cuts the plus strand for every TarBase row -- which is what the centre
            # assertion below caught when this script first ran.
            minus = str(r.strand) in ("Minus", "-")
            s = cut(fa, str(r.chromosome), lo, hi, minus, win=CTX_LEN)
            out.append(s if len(s) == CTX_LEN else None)
    return out


def build_one(name: str, fa: Fasta, T) -> None:
    prefix = name[:-len("_twin")]
    raw = pd.read_csv(D / f"{name}.tsv", sep="\t")
    pos = pd.read_csv(D / f"{prefix}_positives.tsv", sep="\t")
    meta = pd.read_csv(D / f"{prefix}_meta.tsv", sep="\t")
    # The same assignment that wrote the set, so `keep` indexes the metadata the way the
    # set's positives do. Re-deriving it is safe only because every row is then checked
    # against the set's own `gene` column below.
    _, _, keep = twin_negatives(pos, meta)
    npos = int((raw.label == 1).sum())
    if npos != len(keep):
        sys.exit(f"{name}: {npos} positives on disk but twin_negatives kept {len(keep)} "
                 f"-- the set and {prefix}_positives.tsv are out of step; rebuild")
    ctx = _context(prefix, meta.iloc[keep].reset_index(drop=True), fa, T)

    # Rows eval_viral.load() keeps, in its order: the cached predictions are aligned to
    # that, so `row` has to index it and not the file on disk.
    ok = ~raw.gene.str.upper().str.contains("[^ACGTU]")
    row_of = np.where(ok, np.cumsum(ok) - 1, -1)
    pair_ok = np.array([c is not None for c in ctx])
    for i in range(len(raw)):
        if not ok.iloc[i]:
            pair_ok[i % npos] = False          # drop the twin with its partner
    kept = [j for j in range(npos) if pair_ok[j]]
    rows = []
    for half, j in [(0, j) for j in kept] + [(1, j) for j in kept]:
        i = j + half * npos
        g, c = str(raw.gene.iloc[i]), ctx[j]
        assert c[HALF:HALF + WIN] == g, (name, i, "context centre is not the window")
        rows.append((int(row_of[i]), g, c, str(raw.noncodingRNA.iloc[i]),
                     int(raw.label.iloc[i])))
    out = pd.DataFrame(rows, columns=COLS)
    OUTD.mkdir(parents=True, exist_ok=True)
    f = OUTD / f"{name}.tsv.gz"
    cachekey.drop(f)
    out.to_csv(f, sep="\t", index=False)
    # Keyed to the parent set, so a rebuilt set invalidates this table rather than
    # leaving it to be read against rows it was not cut from.
    cachekey.write(f, EV.set_key(EV.load(name)))
    dropped = npos - len(kept)
    print(f"{name:28} {len(out):>7,} rows ({len(kept):,} pairs; {dropped:,} dropped: "
          f"{'unplaceable in spliced space' if '_spliced' in prefix else 'off-contig'}"
          f" or non-ACGTU window) -> {f.name}", flush=True)


def cmd_build(only: list[str] | None) -> None:
    fa, T = Fasta(), Transcripts()
    for name in (only or SETS):
        if not (D / f"{name}.tsv").exists():
            continue
        build_one(name, fa, T)
    fa.close()


# --------------------------------------------------------------------- predict
def _model():
    """ctxFar in eval mode, with its provenance printed."""
    if not CKPT.exists():
        sys.exit(f"no ctxFar checkpoint at {CKPT} -- set MRESEEKER_CTXFAR")
    if not (CODE / "cnn_branches_mreseeker.py").exists():
        sys.exit(f"no ctx-capable model code at {CODE} -- set MRESEEKER_CTX_CODE")
    sys.path.insert(0, str(CODE))
    import torch                                                 # noqa: PLC0415
    import cnn_branches_mreseeker as M                            # noqa: PLC0415
    if M.MRE_LEN != CTX_LEN:
        sys.exit(f"MRESEEKER_MRE_LEN={M.MRE_LEN}, need {CTX_LEN}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = M._load_ckpt_model(str(CKPT), dev)
    print(f"ctxFar: {CKPT}\n  code: {CODE}\n  model_args: {ck['model_args']}\n"
          f"  mre_len {ck['mre_len']}, epoch {ck.get('epoch')}, "
          f"weights {ck.get('weights')}, device {dev}", flush=True)
    return M, model, dev


def _score_rows(M, model, dev, df: pd.DataFrame) -> np.ndarray:
    from torch.utils.data import DataLoader                       # noqa: PLC0415
    ds = M.MiRNAInteractionDataset.from_df(df, has_labels=False, mre_col="gene_ctx",
                                           mirna_col="noncodingRNA")
    lg, _ = M.predict_logits(model, DataLoader(ds, batch_size=256, shuffle=False,
                                               num_workers=4, pin_memory=True), dev)
    return 1.0 / (1.0 + np.exp(-np.asarray(lg, dtype=np.float64)))


def ctx_key(df: pd.DataFrame) -> str:
    return cachekey.rows_key(df, cols=("gene_ctx", "noncodingRNA"), kind="ctx550")


def calib_rows() -> pd.DataFrame:
    """ctxFar's calibration rows: held-out human manakov_test, in its own input format.

    Not the same rows ``eval_viral.calib_rows()`` uses -- those are 50-nt windows, and
    these are the 3'UTR-placed subset for which 550 nt of spliced context exists. Same
    data, same held-out split, a different view of it; which is why the output table
    carries a ``calibration`` column instead of letting the thresholds look interchangeable.
    """
    if not CALIB.exists():
        return pd.DataFrame(columns=["gene_ctx", "noncodingRNA", "label"])
    df = pd.read_csv(CALIB, sep="\t", usecols=["gene_ctx", "noncodingRNA", "label"])
    if len(df) > CALIB_N:
        df = df.sample(CALIB_N, random_state=0).reset_index(drop=True)
    return df


def cmd_predict(only: list[str] | None) -> None:
    jobs = []
    for name in (only or SETS):
        f = OUTD / f"{name}.tsv.gz"
        if f.exists():
            jobs.append((name, pd.read_csv(f, sep="\t")))
    cal = calib_rows()
    if len(cal):
        jobs.append(("calib", cal))
    todo = []
    for name, df in jobs:
        p = OUTD / f"pred_{MODEL}_{name}.npy"
        st = cachekey.state(p, ctx_key(df))
        if st == "fresh":
            print(f"{MODEL:8} {name:28} cached")
            continue
        if st != "absent":
            print(f"{MODEL:8} {name:28} cache {st} -- rescoring")
        todo.append((name, df, p))
    if not todo:
        return
    M, model, dev = _model()
    for name, df, p in todo:
        key = ctx_key(df)
        cachekey.drop(p)
        np.save(p, _score_rows(M, model, dev, df))
        cachekey.write(p, key)
        print(f"{MODEL:8} {name:28} n={len(df):>7,} -> {p.name}", flush=True)


# ------------------------------------------------------------------------ froc
def cmd_froc(arm: str, chunk: int = 100_000, spliced: bool = False) -> None:
    """Score the free-response scan with ctxFar, into the FROC arm's own cache.

    The scan space, the row order and the positives mapping are froc_scan.py's and are
    not touched: ``iter_chunks(win=550)`` walks the identical (gene x interval x miRNA)
    order and cuts the same centres with more flank, so the result is a drop-in
    ``scores_ctxFar.npy`` that ``froc_scan.py score`` and ``ladder`` pick up by glob. It
    is fingerprinted with ``froc_scan.space_key``, the same key every other score vector
    in that directory carries, so it cannot be read against a rebuilt space.

    This runs as its own process on purpose. ``MRESEEKER_MRE_LEN`` is exported to 550
    here, and ``src/cnn/predict_cnn.py`` -- which eval_viral spawns for MRESeeker -- reads
    the same variable: scoring both in one process would hand the 50-nt model a 550-nt
    window length and silently cut every window to the wrong size.

    ``--spliced`` takes the 550 nt from the mature transcript instead of hg38, which is
    the input ctxFar was trained on: a genomic cut crosses introns in a multi-exon 3'UTR.
    The scan space, the centres and the row order are identical either way, so the two
    passes are comparable with each other and with the four 50-nt predictors already
    scored. What differs is coverage: a centre that no transcript of its gene can place
    -- intronic in all of them, or closer than 275 nt to every end -- is scored NaN, and
    `froc_scan.py score` already maps a non-finite score to -inf, so such a row can never
    pass a threshold. That is the honest treatment (a model that cannot see a row cannot
    detect it) but it caps recall, so the placement rate and the share of positives with
    at least one placed row are printed and belong next to the result.
    """
    import froc_scan as F                                          # noqa: PLC0415
    key = F.require_space(arm)
    out = F.OUTD / arm
    name = f"{MODEL}_spliced" if spliced else MODEL
    p = out / f"scores_{name}.npy"
    st = cachekey.state(p, key)
    if st == "fresh":
        print(f"{name}: already scored for this scan space")
        return
    if st != "absent":
        print(f"{name}: cache {st} -- rescoring")
    M, model, dev = _model()
    acc, plc, rows = [], [], 0
    for k, df in enumerate(F.iter_chunks(arm, chunk=chunk, win=CTX_LEN, spliced=spliced)):
        s = _score_rows(M, model, dev,
                        df.rename(columns={"gene": "gene_ctx"})).astype(np.float32)
        ok = df.placed.to_numpy()
        s[~ok] = np.nan            # unplaceable: not scored, and not guessed from hg38
        acc.append(s)
        plc.append(ok)
        rows += len(df)
        print(f"  chunk {k:>5}  rows={rows:>12,}  placed={ok.mean():.3f}", flush=True)
    sc = np.concatenate(acc)
    v = out / "valid.npy"
    if v.exists() and len(np.load(v, mmap_mode="r")) != len(sc):
        sys.exit(f"{name} produced {len(sc):,} rows but the arm plans "
                 f"{len(np.load(v, mmap_mode='r')):,} -- row order diverged, not saving")
    cachekey.drop(p)
    np.save(p, sc)
    cachekey.write(p, key)
    placed = np.concatenate(plc)
    pf = out / f"placed_{name}.npy"
    cachekey.drop(pf)
    np.save(pf, placed)
    cachekey.write(pf, key)
    ix = F.index_arm(arm)
    reach = sum(1 for r in ix["pos_rows"] if placed[r].any())
    print(f"scored {rows:,} rows -> {p}\n"
          f"  placed in spliced space: {placed.mean():.1%} of rows; "
          f"{reach:,}/{len(ix['pos_rows']):,} positives ({reach / len(ix['pos_rows']):.1%}) "
          f"keep at least one scorable window -- that is this arm's recall ceiling")


# ----------------------------------------------------------------------- score
def _thresholds_ctx() -> dict[str, float]:
    """ctxFar's Youden and 10%-FPR points on its own calibration table."""
    from sklearn.metrics import roc_curve                         # noqa: PLC0415
    cal = calib_rows()
    p = OUTD / f"pred_{MODEL}_calib.npy"
    if not len(cal) or cachekey.state(p, ctx_key(cal)) != "fresh":
        print("  no usable ctxFar calibration: thresholds will be NaN "
              f"(expected {p.name}; set MRESEEKER_CTX_CALIB and re-run predict)")
        return {"youden": float("nan"), "fpr10": float("nan")}
    fpr, tpr, thr = roc_curve(cal.label.to_numpy(), np.load(p))
    # Last threshold still inside the budget, as fpr_threshold() does it: searchsorted's
    # first index at fpr >= budget overshoots.
    i = max(int(np.searchsorted(fpr, 0.10, side="right")) - 1, 0)
    return {"youden": float(thr[np.argmax(tpr - fpr)]), "fpr10": float(thr[i])}


def cmd_score() -> None:
    from sklearn.metrics import average_precision_score, roc_auc_score   # noqa: PLC0415
    thr_ctx = _thresholds_ctx()
    others = sorted({p.name[len("pred_"):-len("_viral_twin.npy")]
                     for p in D.glob("pred_*_viral_twin.npy")})
    print(f"paired against: {others}")
    rows = []
    for name in SETS:
        f = OUTD / f"{name}.tsv.gz"
        if not f.exists():
            continue
        full = EV.load(name)
        if cachekey.state(f, EV.set_key(full)) != "fresh":
            print(f"  SKIP {name}: context table was cut from a different build of the "
                  f"set -- re-run `build`")
            continue
        ctx = pd.read_csv(f, sep="\t")
        pc = OUTD / f"pred_{MODEL}_{name}.npy"
        idx = ctx.row.to_numpy()
        y = ctx.label.to_numpy()
        # Strata are defined on the whole set (the seed-free mask is computed on its
        # positives and tiled), then restricted to the context rows -- so a stratum means
        # the same thing here as in results/viral_evaluation.csv.
        masks = {k: v[idx] for k, v in EV.strata(name, full).items()}
        preds = {}
        if cachekey.state(pc, ctx_key(ctx)) == "fresh":
            preds[MODEL] = (np.load(pc), "manakov_test ctx550 (3'UTR rows)", thr_ctx)
        else:
            print(f"  SKIP {MODEL}/{name}: prediction cache "
                  f"{cachekey.state(pc, ctx_key(ctx))} -- re-run `predict`")
        for n in others:
            p = D / f"pred_{n}_{name}.npy"
            if cachekey.state(p, EV.set_key(full)) != "fresh":
                continue
            preds[n] = (np.load(p)[idx], "manakov_test 50-nt", EV.thresholds(n))
        for n, (sc, calib, thr) in preds.items():
            for stn, m in masks.items():
                yy, vv = y[m], sc[m]
                if len(set(yy)) < 2:
                    continue
                p1 = vv[yy == 1]
                rows.append(dict(
                    dataset=name, stratum=stn, predictor=n, calibration=calib,
                    n_samples=int(m.sum()), n_positive=int((yy == 1).sum()),
                    n_negative=int((yy == 0).sum()),
                    average_precision=average_precision_score(yy, vv),
                    roc_auc=roc_auc_score(yy, vv),
                    twin_auc=EV.twin_auc(vv, yy),
                    twin_auc_lo=EV.twin_auc_ci(vv, yy)[0],
                    twin_auc_hi=EV.twin_auc_ci(vv, yy)[1],
                    twin_p=EV.twin_p(vv, yy),
                    recall_at_0p5=float((p1 >= 0.5).mean()),
                    recall_at_0p7=float((p1 >= 0.7).mean()),
                    recall_at_youden=float((p1 >= thr["youden"]).mean()),
                    recall_at_fpr10=float((p1 >= thr["fpr10"]).mean()),
                    thr_youden=thr["youden"], thr_fpr10=thr["fpr10"]))
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 30,
                           "display.max_rows", 400):
        print(out[["dataset", "stratum", "predictor", "n_samples", "average_precision",
                   "roc_auc", "twin_auc", "twin_auc_lo", "twin_auc_hi", "twin_p",
                   "recall_at_0p5", "recall_at_fpr10"]].to_string(index=False))
    print(f"\n-> {OUT}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["build", "predict", "score", "froc"])
    ap.add_argument("--sets", nargs="+", default=None)
    ap.add_argument("--arm", default="utr3", help="froc: which scan arm")
    ap.add_argument("--spliced", action="store_true",
                    help="froc: cut context from the mature transcript, not hg38")
    a = ap.parse_args()
    if a.cmd == "build":
        cmd_build(a.sets)
    elif a.cmd == "predict":
        cmd_predict(a.sets)
    elif a.cmd == "froc":
        cmd_froc(a.arm, spliced=a.spliced)
    else:
        cmd_score()
    return 0


if __name__ == "__main__":
    sys.exit(main())
