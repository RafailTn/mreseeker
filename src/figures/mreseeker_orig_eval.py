#!/usr/bin/env python3
"""MRESeeker (cnn_checkpoints/mreseeker.pt) on the original 50-nt windows of the eight README benchmark sets.

Same inputs and row filter as mirbench_orig_eval.py (data/mirbench_orig/<set>.tsv; rows with a non-ACGT base in
the window left out). Scores each set with src/cnn/predict_cnn.py, keeps the predictions next to the input as
data/mirbench_orig/pred_mreseeker_<set>.tsv (reused if present), and writes results/mreseeker_orig_evaluation.csv
in the column layout of results/mirbench_orig_evaluation.csv. Run in the cnn env:

    pixi run --manifest-path dependencies/cnn/pixi.toml python3 src/figures/mreseeker_orig_eval.py
"""
import os
import subprocess
import sys

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = f"{ROOT}/data/mirbench_orig"
CKPT = f"{ROOT}/cnn_checkpoints/mreseeker.pt"
OUT = f"{ROOT}/results/mreseeker_orig_evaluation.csv"
SETS = ["klimentova_test", "hejret_test", "manakov_test", "manakov_leftout", "gse304955", "gse263552",
        "gse180129_HSPC", "gse180129_Kasumi1"]


def main():
    rows = []
    for s in SETS:
        pred = f"{D}/pred_mreseeker_{s}.tsv"
        if not os.path.exists(pred):
            subprocess.run([sys.executable, f"{ROOT}/src/cnn/predict_cnn.py", "--checkpoint", CKPT,
                            "--input", f"{D}/{s}.tsv", "-o", pred, "--mre-col", "gene",
                            "--mirna-col", "noncodingRNA"], check=True)
        p = pd.read_csv(pred, sep="\t", usecols=["gene", "label", "interaction_probability"])
        p = p[~p.gene.str.upper().str.contains("[^ACGTU]")]
        ap = average_precision_score(p.label, p.interaction_probability)
        auc = roc_auc_score(p.label, p.interaction_probability)
        rows.append(dict(dataset=s, predictor="MRESeeker", n_samples=len(p), n_positive=int(p.label.sum()),
                         n_negative=int((p.label == 0).sum()), average_precision=ap, roc_auc=auc))
        print(f"{s:18} n={len(p):>7,} AP={ap:.4f} AUC={auc:.4f}", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)


if __name__ == "__main__":
    main()
