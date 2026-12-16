#!/usr/bin/env python3
"""Published miRBench predictors on the original 50-nt windows of all eight test sets (README benchmark panel).

Inputs: data/mirbench_orig/<set>.tsv with columns gene (50-nt MRE window, as built: no re-centring, no row
removal), noncodingRNA, noncodingRNA_fam, label. Sets: the four miRBench test sets (Klimentova, Hejret, Manakov test,
Manakov leftout) and four chimeric eCLIP cell-line sets (GSE304955 SAEC, GSE263552 SUM159PT, GSE180129 HSPC and
Kasumi-1). Runs in the pinned miRBench env (Python 3.8 + TF 2.13 + torch 1.9; dependencies/mirbench/pixi.toml,
which pins the miRBench commit these predictions were made with), not in dependencies/cnn:

    pixi run --frozen --manifest-path dependencies/mirbench/pixi.toml python3 \
        src/figures/mirbench_orig_eval.py [predictor ...]

Writes data/mirbench_orig/pred_<predictor>_<set>.npy and results/mirbench_orig_evaluation.csv (columns as
results/mirbench_predictor_evaluation.csv). Pairs already in the CSV are skipped, so a run resumes. Random = uniform
scores, numpy seed 0 (the package has no Random predictor). Rows whose window has a non-ACGT base are left out of
every predictor, since TargetScanCnn cannot encode N (one SAEC row).

On the five sets shared with results/mirbench_predictor_evaluation.csv the windows are identical:
miRBenchCNN_Manakov reproduces those numbers to >=7 decimals, so TargetScanCnn rows for those five were copied
from it rather than re-run (~1.5 h).
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = f"{ROOT}/data/mirbench_orig"
OUT = f"{ROOT}/results/mirbench_orig_evaluation.csv"
SETS = ["klimentova_test", "hejret_test", "manakov_test", "manakov_leftout", "gse304955", "gse263552",
        "gse180129_HSPC", "gse180129_Kasumi1"]
DEFAULT = ["miRBenchCNN_Manakov", "TargetScanCnn_McGeary2019", "Random"]
CHUNK = 50000


def load(s):
    """The set without rows whose window has a non-ACGT base (TargetScanCnn cannot encode N; one SAEC row)."""
    df = pd.read_csv(f"{D}/{s}.tsv", sep="\t")
    return df[~df.gene.str.upper().str.contains("[^ACGTU]")].reset_index(drop=True)


def predict(name, df):
    if name == "Random":
        return np.random.default_rng(0).random(len(df))
    from miRBench.encoder import get_encoder
    from miRBench.predictor import get_predictor
    enc, pr = get_encoder(name), get_predictor(name)
    out = [np.asarray(pr(enc(df.iloc[i:i + CHUNK].reset_index(drop=True)))).reshape(-1)
           for i in range(0, len(df), CHUNK)]
    return np.concatenate(out).astype(float)


def main():
    names = sys.argv[1:] or DEFAULT
    rows = pd.read_csv(OUT).to_dict("records") if os.path.exists(OUT) else []
    done = {(r["dataset"], r["predictor"]) for r in rows if not isinstance(r.get("error"), str)}
    for name in names:
        for s in SETS:
            if (s, name) in done:
                continue
            df = load(s)
            t0, err = time.time(), ""
            try:
                p = predict(name, df)
                assert len(p) == len(df), (len(p), len(df))
                np.save(f"{D}/pred_{name}_{s}.npy", p)
                ap, auc = average_precision_score(df.label, p), roc_auc_score(df.label, p)
            except Exception as e:  # keep going, record the failure
                ap = auc = np.nan
                err = f"{type(e).__name__}: {e}"
            dt = round(time.time() - t0, 1)
            rows = [r for r in rows if (r["dataset"], r["predictor"]) != (s, name)]
            rows.append(dict(dataset=s, predictor=name, n_samples=len(df), n_positive=int(df.label.sum()),
                             n_negative=int((df.label == 0).sum()), average_precision=ap, roc_auc=auc,
                             runtime_seconds=dt, error=err))
            pd.DataFrame(rows).to_csv(OUT, index=False)
            print(f"{name:28} {s:18} n={len(df):>7,} AP={ap:.4f} AUC={auc:.4f} {dt:>7.1f}s {err}", flush=True)


if __name__ == "__main__":
    main()
