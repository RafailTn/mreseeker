#!/usr/bin/env python3
"""Score the viral benchmark and report every metric, per stratum.

Two halves, run separately because the competitors need their own Python 3.8
environment, exactly as the eight-set README panel does:

    # 1. competitors (miRBench env)
    pixi run --frozen --manifest-path dependencies/mirbench/pixi.toml python3 src/viral/eval_viral.py predict \\
        TargetScanCnn_McGeary2019 Random        # Seed6mer/MRESeeker run under pixi
    # 2. MRESeeker, then the metrics (cnn env)
    pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 \\
        src/viral/eval_viral.py predict MRESeeker
    pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 \\
        src/viral/eval_viral.py score

``predict`` caches one ``data/viral/pred_<predictor>_<set>.npy`` per pair and skips
what is already there *and still matches its input*, so either half can be re-run alone.
Matching is by content: every cached array carries a ``.sha256`` sidecar fingerprinting
the rows it was computed from (see ``cachekey.py``), because these arrays are aligned to
their set by row position alone and a rebuild can reorder rows without changing their
count. ``score`` refuses an array whose fingerprint is missing or stale rather than
reporting it. Arrays predating the fingerprints are keyed in place by
``eval_viral.py adopt``, which asserts the sets on disk are the ones they were computed
from -- a claim this code cannot check, hence a separate command.

The ``provenance`` set is a control, not a benchmark: see ``make_negatives.py``. Read a
``siteswap`` AUROC only against the same predictor's ``provenance`` AUROC.

Metrics
-------
APS and AUROC, as in ``src/figures/{mirbench,mreseeker}_orig_eval.py``; plus **twin AUC**
on the twin set, where positive and negative share a window so only miRNA-specific signal
can move it.

Recall is reported four ways, because microT-CNN's published 0.5/0.7 thresholds are on
*its* score scale and a raw comparison across models would be meaningless:

* ``recall@0.5`` / ``recall@0.7`` -- the raw numbers, for literal comparability. These
  are meaningless for a predictor that does not emit a probability (``Seed6mer`` returns
  a site count), which is exactly why the calibrated columns below exist;
* ``recall@youden`` -- at each predictor's own Youden point on ``manakov_test``;
* ``recall@fpr10`` -- at the threshold giving 10% FPR on ``manakov_test``, the one
  genuinely matched operating point available across predictors.

The last two are calibrated on human data the viral set never touches, so they put every
predictor on the same footing.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent.parent
D = ROOT / "data" / "viral"
CKPT = ROOT / "cnn_checkpoints" / "mreseeker.pt"
CALIB = ROOT / "data" / "mirbench_orig" / "manakov_test.tsv"
OUT = ROOT / "results" / "viral_evaluation.csv"
# Full set names, so the viral arm and the human host control sit side by side. The
# three `*_hyb_*` sets come from the authors' own chimeric-read calls (src/viral/hyb_sites.py)
# rather than from TarBase, and they are what gives panel (b)'s curation axis its
# unfiltered end: `kshv_hyb` keeps every hybrid, `kshv_hyb_min2` applies the papers' own
# two-read criterion, and `hosthyb` is the human-miRNA control from the same libraries.
SETS = ["viral_twin", "viral_siteswap", "viral_provenance", "host_twin", "microt_twin",
        "kshv_hyb_twin", "kshv_hyb_min2_twin", "hosthyb_twin",
        # EBV CLASH, reprocessed from GSE147228's raw reads (src/viral/hyb_sites.py
        # --study ungerleider2021-*). A second virus in two more cell lines, built by
        # exactly the chain above, with its own host control from the same libraries:
        # `ebv_*host` is to `ebv_*` what `hosthyb` is to `kshv_hyb`.
        "ebv_snu719_twin", "ebv_snu719_min2_twin", "ebv_snu719host_twin",
        "ebv_akata_twin", "ebv_akata_min2_twin", "ebv_akatahost_twin",
        # Spliced-window counterfactuals (src/viral/spliced_windows.py): the same sites
        # with the 50 nt taken from the mature transcript instead of the genome. Parallel
        # to the four coordinate-sound sets, never replacing them -- the genomic cut is
        # what every published number in results/viral/ uses, and what makes the
        # cross-set comparison with the TarBase sets valid. Those sets (viral_*, host_twin)
        # get no spliced twin: their coordinates are in the wrong space to begin with
        # (results/viral/README.md, Methods: coordinate provenance), so splicing them
        # would be lifting a broken coordinate into a cleaner
        # space and reporting the result as an improvement.
        "microt_spliced_twin", "kshv_hyb_spliced_twin",
        "kshv_hyb_min2_spliced_twin", "hosthyb_spliced_twin"]
# Scored elsewhere, predicted here. The gene-level arm (src/viral/eval_transcript.py) needs
# its windows run through the same predictors and the same caching as everything else, but
# a window-level AUROC of a gene-level task means nothing, so `score` must skip it.
PREDICT_ONLY = ["genelevel"]
CHUNK = 50_000
# Worker processes for the miRBench predictors; 0/1 = the serial path, unchanged.
# Set by `--workers` (see mirbench_parallel.py for why, and what it may not change).
WORKERS = 0
# Rows of manakov_test used to calibrate operating points. The full 324k table costs
# TargetScanCnn ~1.5 h and buys nothing: the thresholds only need a stable FPR estimate,
# and 50k rows pin a 10% FPR to well under a percentage point. Seeded, so it is fixed.
CALIB_N = 50_000


def _ck():
    """The cache-key helpers. Imported late: this file's directory only joins sys.path in
    ``__main__``, and froc_scan.py imports this module with its own path already set."""
    if str(_HERE) not in sys.path:
        sys.path.insert(0, str(_HERE))
    import cachekey                                                 # noqa: PLC0415
    return cachekey


def set_key(df: pd.DataFrame) -> str:
    """Fingerprint of the predictor input a cached array must match."""
    return _ck().rows_key(df)


def load(name: str) -> pd.DataFrame:
    """One benchmark set, row-filtered exactly as the eight README sets are."""
    df = pd.read_csv(D / f"{name}.tsv", sep="\t")
    return df[~df.gene.str.upper().str.contains("[^ACGTU]")].reset_index(drop=True)


def calib_rows() -> pd.DataFrame:
    """The manakov_test subsample the operating points are calibrated on."""
    df = pd.read_csv(CALIB, sep="\t")
    df = df[~df.gene.str.upper().str.contains("[^ACGTU]")].reset_index(drop=True)
    if len(df) > CALIB_N:
        df = df.sample(CALIB_N, random_state=0).reset_index(drop=True)
    return df


# --------------------------------------------------------------------- predict
def predict(name: str, df: pd.DataFrame) -> np.ndarray:
    if name == "Random":
        return np.random.default_rng(0).random(len(df))
    if name == "Seed6mer":
        # Occurrences of the reverse complement of miRNA nt 2-7 in the window. The 6mer
        # core is the pairing every canonical site class contains, so counting it is the
        # most permissive seed rule available -- and unlike miRBench's Seed7mer it is
        # computed here, so it needs no py3.8 environment and is identical to the rule
        # used by froc_scan.py. Score is a small integer, hence `coarse` handling below.
        from sites import dna, rc                                   # noqa: PLC0415
        return np.array([float(dna(g).count(rc(dna(m)[1:7])))
                         for g, m in zip(df.gene, df.noncodingRNA)])
    if name == "MRESeeker":
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            i, o = Path(td) / "in.tsv", Path(td) / "out.tsv"
            df.to_csv(i, sep="\t", index=False)
            subprocess.run([sys.executable, str(ROOT / "src/cnn/predict_cnn.py"),
                            "--checkpoint", str(CKPT), "--input", str(i), "-o", str(o),
                            "--mre-col", "gene", "--mirna-col", "noncodingRNA",
                            "--no-dedup", "--batch-size", "1024"], check=True)
            return pd.read_csv(o, sep="\t").interaction_probability.to_numpy(float)
    if WORKERS > 1:
        # Shard the miRBench predictors over processes. Imported here, and the parent
        # deliberately does not touch TensorFlow on this path: the workers are forked.
        import mirbench_parallel                                    # noqa: PLC0415
        return mirbench_parallel.predict(name, df, WORKERS)
    from miRBench.encoder import get_encoder
    from miRBench.predictor import get_predictor
    enc, pr = get_encoder(name), get_predictor(name)
    out = [np.asarray(pr(enc(df.iloc[i:i + CHUNK].reset_index(drop=True)))).reshape(-1)
           for i in range(0, len(df), CHUNK)]
    return np.concatenate(out).astype(float)


def cmd_predict(names: list[str], only: set[str] | None = None) -> None:
    """Score each predictor on every set, caching one .npy per (predictor, set).

    ``only`` restricts the sets, which is what makes a long run recoverable: a set built
    *after* a predict job started is invisible to it (the loop checks existence as it
    gets there), and re-running the whole sweep to pick up one new set would re-pay for
    the expensive competitor. Pass the set names after ``--sets``.
    """
    for name in names:
        for s in SETS + PREDICT_ONLY + ["calib"]:
            if only and s not in only:
                continue
            if s != "calib" and not (D / f"{s}.tsv").exists():
                continue                      # an arm that has not been built yet
            p = D / f"pred_{name}_{s}.npy"
            df = calib_rows() if s == "calib" else load(s)
            # Content, not row count: rebuilding the sets from a corrected input once
            # reordered 20 of 24 cached arrays without changing the length of any of
            # them, so a length check would have reused every one against the wrong
            # windows. `unkeyed` is an array from before the fingerprints -- recomputed
            # here, or keyed by `adopt` if recomputing is too expensive to repeat.
            key = set_key(df)
            st = _ck().state(p, key)
            if st == "fresh":
                print(f"{name:26} {s:10} cached")
                continue
            if st != "absent":
                print(f"{name:26} {s:10} cache {st} -- rescoring")
            t0 = time.time()
            _ck().drop(p)                   # no stale fingerprint if the scoring dies
            np.save(p, predict(name, df))
            _ck().write(p, key)
            print(f"{name:26} {s:10} n={len(df):>7,} {time.time() - t0:>7.1f}s", flush=True)


# ----------------------------------------------------------------------- score
def twin_auc(scores: np.ndarray, label: np.ndarray) -> float:
    """Mean P(positive > its twin). Twin sets are built as [all positives, all negatives]
    in the same window order, so the halves line up by position."""
    pos, neg = scores[label == 1], scores[label == 0]
    n = min(len(pos), len(neg))
    if n == 0:
        return float("nan")
    a, b = pos[:n], neg[:n]
    return float(np.mean((a > b) + 0.5 * (a == b)))


def twin_p(scores: np.ndarray, label: np.ndarray) -> float:
    """Exact two-sided p-value for twin AUC against chance.

    Under the null the model cannot tell a positive from its twin, so each pair is a fair
    coin and the number of wins is Binomial(n, 1/2). The bootstrap CI does not test this:
    it describes the spread of *this* score vector, so an unlucky draw can produce a CI
    that excludes 0.5 -- the uniform-random predictor does exactly that on host_twin
    (0.535, CI [0.508, 0.561]), at p = 0.009, which is the false positive you would expect
    to see occasionally. Quote this column, not the CI, when claiming "above chance".
    """
    from scipy.stats import binomtest
    pos, neg = scores[label == 1], scores[label == 0]
    n = min(len(pos), len(neg))
    if n < 20:
        return float("nan")
    a, b = pos[:n], neg[:n]
    wins = int((a > b).sum())
    ties = int((a == b).sum())
    eff = n - ties                      # ties carry no evidence either way
    if eff == 0:
        return 1.0
    return float(binomtest(wins, eff, 0.5).pvalue)


def twin_auc_ci(scores: np.ndarray, label: np.ndarray, n_boot: int = 2000,
                seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap over twin pairs.

    Without this a twin AUC of 0.502 cannot be told from 0.500, and "no miRNA-specific
    signal" is the headline claim of this benchmark -- it needs an interval, not a point.
    """
    pos, neg = scores[label == 1], scores[label == 0]
    n = min(len(pos), len(neg))
    if n < 20:
        return (float("nan"), float("nan"))
    w = (pos[:n] > neg[:n]) + 0.5 * (pos[:n] == neg[:n])
    rng = np.random.default_rng(seed)
    draws = w[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    return (float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)))


def pooled_ci(scores: np.ndarray, label: np.ndarray, n_boot: int = 2000,
              seed: int = 0) -> tuple[float, float, float, float]:
    """Percentile CIs for plain ROC AUC and average precision: ``(auc_lo, auc_hi,
    ap_lo, ap_hi)``.

    Resampling is over **twin pairs**, not rows, for the reason given in ``strata``: a
    negative is its positive's own window re-paired with another miRNA, so the two rows
    are not independent draws and a row bootstrap would treat them as if they were. On
    the shipped sets the two agree to the fourth decimal (0.0107 vs 0.0108 width for
    MRESeeker on ``kshv_hyb_min2_twin``), so this is the principled choice rather than a
    consequential one -- but it costs nothing, and the small sets, where any difference
    would surface, are exactly the ones worth getting right.

    Two readings to keep in mind. ``average_precision`` depends on class balance, which a
    twin set fixes at 50/50 by construction, so its interval is not comparable with the
    free-response arm's, where positives are ~0.02-0.04% of slots. And a percentile
    bootstrap on an AUC near 0.5 is mildly anti-conservative: for ``viral_twin``, where
    MRESeeker sits at 0.530, the paired permutation ``twin_p`` is the test to lean on.

    Both statistics are recomputed from value *counts* rather than by re-sorting each
    resample: every draw is a multiset of the same <=2n distinct scores, so binning the
    drawn indices and walking the shared sorted grid gives exactly what ``roc_auc_score``
    and ``average_precision_score`` return, ties included, without 2000 sorts. Calling
    sklearn in the loop costs ~70 s for the largest set and ~7 h over the 372 twin rows
    of a full run; this is ~100x faster, which is the difference between a column that
    exists and one that does not. ``_pooled_check`` asserts the equivalence.
    """
    pos, neg = scores[label == 1], scores[label == 0]
    n = min(len(pos), len(neg))
    if n < 20:
        return (float("nan"),) * 4
    pos, neg = pos[:n], neg[:n]

    # Shared ascending grid of distinct scores; each arm indexes into it.
    grid = np.unique(np.r_[pos, neg])
    ip = np.searchsorted(grid, pos)
    i_n = np.searchsorted(grid, neg)
    u = len(grid)

    rng = np.random.default_rng(seed)
    aucs = np.empty(n_boot)
    aps = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        cp = np.bincount(ip[i], minlength=u).astype(np.float64)
        cn = np.bincount(i_n[i], minlength=u).astype(np.float64)
        # AUC: Mann-Whitney with mid-ranks for ties -- each positive beats the negatives
        # strictly below it and halves with those at its own value.
        n_less = np.r_[0.0, np.cumsum(cn)[:-1]]
        aucs[b] = float((cp * (n_less + cn / 2.0)).sum() / (n * n))
        # AP: step-wise sum over descending distinct thresholds, as sklearn computes it
        # (no interpolation), so tied scores form one threshold group.
        tp = np.cumsum(cp[::-1])
        fp = np.cumsum(cn[::-1])
        # A grid value no draw selected has tp+fp == 0; its precision is undefined but
        # its recall step is 0, so it must contribute 0 rather than a NaN that would
        # poison the sum. `where=` keeps it out of the division entirely.
        den = tp + fp
        prec = np.divide(tp, den, out=np.zeros_like(tp), where=den > 0)
        aps[b] = float(((cp[::-1] / n) * prec).sum())
    return (float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5)),
            float(np.percentile(aps, 2.5)), float(np.percentile(aps, 97.5)))


def _pooled_check(scores: np.ndarray, label: np.ndarray, n_draws: int = 40,
                  seed: int = 7) -> tuple[float, float]:
    """Largest absolute disagreement between ``pooled_ci``'s count-based statistics and
    sklearn's, over ``n_draws`` bootstrap resamples: ``(max_auc_err, max_ap_err)``.

    Run by ``selfcheck``. The fast path is only worth having if it is the same number,
    and ties are where a hand-rolled version goes wrong -- ``Seed6mer`` emits a small
    integer, so most of its pairs tie.
    """
    pos, neg = scores[label == 1], scores[label == 0]
    n = min(len(pos), len(neg))
    pos, neg = pos[:n], neg[:n]
    grid = np.unique(np.r_[pos, neg])
    ip, i_n, u = np.searchsorted(grid, pos), np.searchsorted(grid, neg), len(grid)
    lab = np.r_[np.ones(n), np.zeros(n)]
    rng = np.random.default_rng(seed)
    ea = ep = 0.0
    for _ in range(n_draws):
        i = rng.integers(0, n, n)
        cp = np.bincount(ip[i], minlength=u).astype(np.float64)
        cn = np.bincount(i_n[i], minlength=u).astype(np.float64)
        n_less = np.r_[0.0, np.cumsum(cn)[:-1]]
        fast_auc = (cp * (n_less + cn / 2.0)).sum() / (n * n)
        tp, fp = np.cumsum(cp[::-1]), np.cumsum(cn[::-1])
        den = tp + fp
        prec = np.divide(tp, den, out=np.zeros_like(tp), where=den > 0)
        fast_ap = ((cp[::-1] / n) * prec).sum()
        v = np.r_[pos[i], neg[i]]
        # np.fmax, not max(): Python's max(0.0, nan) returns 0.0, so a NaN in the fast
        # path would be reported as perfect agreement.
        ea = np.fmax(ea, abs(fast_auc - roc_auc_score(lab, v)))
        ep = np.fmax(ep, abs(fast_ap - average_precision_score(lab, v)))
        if not (np.isfinite(fast_auc) and np.isfinite(fast_ap)):
            return (float("nan"), float("nan"))
    return (float(ea), float(ep))


def _roc_calib(name: str):
    """ROC of a predictor on the held-out human calibration rows, or None."""
    p = D / f"pred_{name}_calib.npy"
    rows = calib_rows()
    # A stale calibration array would not break anything visibly: it would just move the
    # youden/fpr10 thresholds, and so every calibrated recall column, by an unknown
    # amount. Drop it instead, which shows up as NaN thresholds in the output.
    if _ck().state(p, set_key(rows)) != "fresh":
        if p.exists():
            print(f"  calib cache for {name} is {_ck().state(p, set_key(rows))} "
                  f"-- thresholds unavailable; re-run `predict {name} --sets calib`")
        return None
    s = np.load(p)
    y = rows.label.to_numpy()
    if len(s) != len(y):
        return None
    return roc_curve(y, s)


def fpr_threshold(name: str, budget: float) -> float:
    """Score cutoff whose FPR on held-out *human* data is at most ``budget``.

    This is the only way to compare predictors that emit different quantities: MRESeeker
    a sigmoid in [0.27, 0.95], TargetScanCnn a log-scale KD in [-2.2, 7.1], Seed6mer a
    site count. A shared *number* like 0.5 is three different operating points; a shared
    FPR is one.

    The budget is spent on human data the viral sets never touch, so the realised FPR on
    viral twins is an empirical result, not an assumption -- and worth printing, because
    the two populations are not the same (see sweep_fpr in microt_recall.py).
    """
    r = _roc_calib(name)
    if r is None:
        return float("nan")
    fpr, _, thr = r
    # The *last* threshold whose FPR is still within budget. searchsorted's first index
    # at fpr >= budget overshoots, and with a coarse-grained predictor (Seed6mer emits a
    # handful of distinct counts) it lands below the minimum score, making recall 1.0.
    i = max(int(np.searchsorted(fpr, budget, side="right")) - 1, 0)
    return float(thr[i])


def thresholds(name: str) -> dict[str, float]:
    """Operating points calibrated on manakov_test, which the viral set never touches."""
    r = _roc_calib(name)
    if r is None:
        return {"youden": float("nan"), "fpr10": float("nan")}
    fpr, tpr, thr = r
    return {"youden": float(thr[np.argmax(tpr - fpr)]),
            "fpr10": fpr_threshold(name, 0.10)}


def strata(name: str, df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Row masks: all, seed-novel / seed-shared miRNAs, seed-free windows, and region.

    Every mask is defined on the **positive** of each pair and then applied to both
    members. That matters: ``twin_auc`` compares ``pos[:n]`` with ``neg[:n]`` positionally,
    so a mask that kept a positive while dropping its twin -- which a per-row seed-free
    test would do, since the two rows carry different miRNAs over the same window --
    would silently re-pair every positive with someone else's negative.

    The seed/region strata come from the per-set sidecar ``viral_<set>_strata.tsv``,
    which make_negatives.py writes row-aligned: the twin set can drop pairs, so indexing
    viral_meta.tsv positionally would be wrong. The seed-free mask is computed on the
    positives here and tiled, since the sets are written as ``[positives; negatives]``.
    """
    from sites import sites  # local, self-contained

    sp = D / f"{name}_strata.tsv"
    side = pd.read_csv(sp, sep="\t")
    if len(side) != len(df):
        raise SystemExit(f"{name}_strata.tsv has {len(side)} rows for {len(df)} set "
                         f"rows; re-run make_negatives.py")
    # Equal length is not alignment. make_negatives.py fingerprints the set it cut the
    # sidecar from, so a sidecar left over from an earlier build of a set with the same
    # number of rows is caught here instead of relabelling every stratum silently.
    kst = _ck().state(sp, set_key(df))
    if kst != "fresh":
        raise SystemExit(
            f"{name}_strata.tsv is {kst} for this build of {name}.tsv: "
            + ("it was cut from different rows; re-run make_negatives.py"
               if kst == "stale" else
               "it predates the fingerprints; re-run make_negatives.py, or "
               "`eval_viral.py adopt` if you know the sets have not changed"))
    npos = int((df.label == 1).sum())
    pos = df[df.label == 1]
    tile = lambda v: np.resize(np.asarray(v), len(df))      # [positives; negatives]

    stratum = side.seed_stratum.to_numpy()
    region = side.gene_location.astype(str).to_numpy()
    seedfree = tile(np.array([not sites(g, m)
                              for g, m in zip(pos.gene, pos.noncodingRNA)]))

    out = {"all": np.ones(len(df), bool)}
    for lab in ("seed_novel", "seed_shared"):
        m = stratum == lab
        if m.sum() >= 50 and len(set(df.label[m])) == 2:
            out[lab] = m
    if seedfree.sum() >= 50:
        out["seed_free"] = seedfree
    # Viral qCLASH sites are overwhelmingly in CDS (roughly 25:1 over 3'UTR), which is the
    # opposite of the training distribution's balance. Split on it: a model that works in
    # one region and not the other would otherwise be averaged into looking uniformly flat.
    for r in ("3UTR", "CDS"):
        m = region == r
        if m.sum() >= 50 and len(set(df.label[m])) == 2:
            out[f"region_{r}"] = m
    return out


def cmd_score() -> None:
    names = sorted({p.name[len("pred_"):-len("_viral_twin.npy")]
                    for p in D.glob("pred_*_viral_twin.npy")})
    print(f"predictors found: {names}")
    rows = []
    for s in SETS:
        if not (D / f"{s}.tsv").exists():
            continue
        df = load(s)
        for name in names:
            p = D / f"pred_{name}_{s}.npy"
            if not p.exists():
                continue
            st = _ck().state(p, set_key(df))
            if st != "fresh":
                # Refusing is the point: a positionally-aligned array that no longer
                # matches its set produces numbers that look ordinary and are wrong.
                print(f"  SKIP {name}/{s}: cache {st}"
                      f"{' -- re-run predict' if st == 'stale' else ''}"
                      f"{' -- run `adopt` or re-run predict' if st == 'unkeyed' else ''}")
                continue
            sc = np.load(p)
            if len(sc) != len(df):
                print(f"  SKIP {name}/{s}: {len(sc)} scores for {len(df)} rows")
                continue
            thr = thresholds(name)
            for stn, mask in strata(s, df).items():
                y, v = df.label.to_numpy()[mask], sc[mask]
                if len(set(y)) < 2:
                    continue
                pos = v[y == 1]
                is_twin = s.endswith("_twin")
                tw = twin_auc(v, y) if is_twin else np.nan
                lo, hi = twin_auc_ci(v, y) if is_twin else (np.nan, np.nan)
                tp = twin_p(v, y) if is_twin else np.nan
                # Pairing is what makes the pooled interval well defined, so a non-twin
                # set gets no interval rather than a row-bootstrapped one.
                alo, ahi, plo, phi = (pooled_ci(v, y) if is_twin
                                      else (np.nan,) * 4)
                rows.append(dict(
                    dataset=s, stratum=stn, predictor=name, n_samples=int(mask.sum()),
                    n_positive=int((y == 1).sum()), n_negative=int((y == 0).sum()),
                    average_precision=average_precision_score(y, v),
                    average_precision_lo=plo, average_precision_hi=phi,
                    roc_auc=roc_auc_score(y, v),
                    roc_auc_lo=alo, roc_auc_hi=ahi,
                    twin_auc=tw, twin_auc_lo=lo, twin_auc_hi=hi, twin_p=tp,
                    recall_at_0p5=float((pos >= 0.5).mean()),
                    recall_at_0p7=float((pos >= 0.7).mean()),
                    recall_at_youden=float((pos >= thr["youden"]).mean()),
                    recall_at_fpr10=float((pos >= thr["fpr10"]).mean()),
                    thr_youden=thr["youden"], thr_fpr10=thr["fpr10"]))
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(out[["dataset", "stratum", "predictor", "n_samples", "average_precision",
                   "roc_auc", "roc_auc_lo", "roc_auc_hi",
                   "twin_auc", "twin_auc_lo", "twin_auc_hi", "twin_p",
                   "recall_at_0p5", "recall_at_fpr10"]].to_string(index=False))
    print(f"\n-> {OUT}")


# ----------------------------------------------------------------------- adopt
def cmd_adopt(dry: bool = False) -> None:
    """Fingerprint caches written before ``cachekey.py`` existed, without recomputing.

    What this asserts, and cannot verify: that each unkeyed array was computed from the
    set that is on disk now. Run it only when that is known -- straight after a rebuild
    shown to reproduce the sets, for instance. Otherwise delete the arrays and re-run
    ``predict``, which is always correct and costs about eleven hours for TargetScanCnn,
    which is the only reason this command exists.

    An array whose length disagrees with its set is refused, never keyed: that one the
    code *can* check, and a disagreement proves the assertion false.
    """
    ck = _ck()
    print("adopt: keying unkeyed caches to the sets now on disk."
          f"{'  (dry run)' if dry else ''}\n")
    keyed = refused = already = 0
    for s in SETS + PREDICT_ONLY + ["calib"]:
        if s != "calib" and not (D / f"{s}.tsv").exists():
            continue
        df = calib_rows() if s == "calib" else load(s)
        key = set_key(df)
        targets = sorted(D.glob(f"pred_*_{s}.npy"))
        if s != "calib" and (D / f"{s}_strata.tsv").exists():
            targets.append(D / f"{s}_strata.tsv")
        for f in targets:
            st = ck.state(f, key)
            if st == "fresh":
                already += 1
                continue
            n = (len(np.load(f)) if f.suffix == ".npy"
                 else len(pd.read_csv(f, sep="\t")))
            if st == "stale" or n != len(df):
                why = "fingerprint differs" if st == "stale" else f"{n} rows vs {len(df)}"
                print(f"  REFUSED {f.name:52} {why}")
                refused += 1
                continue
            if not dry:
                ck.write(f, key)
            print(f"  keyed   {f.name:52} n={n:,}")
            keyed += 1
    print(f"\nkeyed {keyed}, already keyed {already}, refused {refused}")
    if refused:
        print("A refused array cannot be salvaged: delete it and re-run `predict`.")
    elif keyed and not dry:
        print("Re-run `score`: it should reproduce results/viral_evaluation.csv exactly, "
              "which is the check that the adoption was sound.")


def cmd_selfcheck(n_draws: int = 40) -> None:
    """Assert the count-based pooled statistics equal sklearn's, on real score arrays.

    `pooled_ci` trades sklearn's implementation for arithmetic over value counts, which
    is only legitimate if it is the *same* number; ties are where such a rewrite breaks,
    and `Seed6mer` emits a small integer, so most of its pairs tie.
    """
    sets = ["kshv_hyb_min2_twin", "ebv_snu719_min2_twin", "ebv_akata_min2_twin",
            "viral_twin", "microt_twin"]
    preds = ["MRESeeker", "Seed6mer", "TargetScanCnn_McGeary2019", "Random"]
    worst_a = worst_p = 0.0
    checked = skipped = 0
    for st in sets:
        try:
            df = load(st)
        except FileNotFoundError:
            print(f"  skip {st}: set not present")
            skipped += 1
            continue
        y = df.label.to_numpy()
        for name in preds:
            f = D / f"pred_{name}_{st}.npy"
            if not f.exists():
                skipped += 1
                continue
            sc = np.load(f)
            if len(sc) != len(y):
                skipped += 1
                continue
            ea, ep = _pooled_check(sc, y, n_draws=n_draws)
            worst_a, worst_p = np.fmax(worst_a, ea), np.fmax(worst_p, ep)
            print(f"  {st:24s} {name:26s} d_auc={ea:.1e}  d_ap={ep:.1e}")
            checked += 1
    tol = 1e-12
    print(f"\nchecked {checked} (skipped {skipped}); "
          f"worst |d_auc| {worst_a:.2e}, worst |d_ap| {worst_p:.2e}")
    if not (worst_a < tol and worst_p < tol):
        sys.exit(f"pooled_ci disagrees with sklearn beyond {tol:g} -- the fast path is "
                 f"not equivalent; do not publish roc_auc_lo/hi or "
                 f"average_precision_lo/hi from it")
    print(f"OK: pooled_ci matches sklearn to < {tol:g} on every array checked")


if __name__ == "__main__":
    sys.path.insert(0, str(_HERE))
    cmd = sys.argv[1] if len(sys.argv) > 1 else "score"
    if cmd == "predict":
        argv = sys.argv[2:]
        only = None
        if "--workers" in argv:
            i = argv.index("--workers")
            WORKERS = int(argv[i + 1])
            argv = argv[:i] + argv[i + 2:]
        if "--sets" in argv:
            i = argv.index("--sets")
            only = set(argv[i + 1:])
            argv = argv[:i]
        cmd_predict(argv or ["MRESeeker"], only)
    elif cmd == "score":
        cmd_score()
    elif cmd == "adopt":
        cmd_adopt("--dry-run" in sys.argv[2:])
    elif cmd == "selfcheck":
        cmd_selfcheck()
    else:
        sys.exit(f"usage: {sys.argv[0]} predict <names...> [--sets <sets...>] "
                 f"| score | adopt [--dry-run] | selfcheck")
