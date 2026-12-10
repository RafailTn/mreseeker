"""Score the 3'UTR context arms, and read out what the distance bias learned.

    # one arm at a time: MRESEEKER_MRE_LEN is an import-time constant
    MRESEEKER_MRE_LEN=1050 python3 src/utr_context/eval_arms.py predict --arm ctxA --seed 42
    MRESEEKER_MRE_LEN=150  python3 src/utr_context/eval_arms.py predict --arm base150 --seed 42

    python3 src/utr_context/eval_arms.py score          # reads the .npy files, loads no model
    MRESEEKER_MRE_LEN=1050 python3 src/utr_context/eval_arms.py bias --arm ctxA --seed 42

`predict` writes data/utr_context/arms/<arm>/s<seed>/pred_<set>.npy, row-aligned with
data/utr_context/ctx<len>/<set>.tsv.gz. `score` compares every arm against base150 on the same rows:
auPRC, AUROC and twin-paired AUC (the metric that isolates miRNA-specific signal, since a twin pair
shares the window *and* the whole context), with 95% CIs from resampling 3'UTRs.

`bias` prints b(d) per head on a distance grid and writes the curve, which is the free diagnostic:
a head with a peak at 8-40 nt would match the cooperativity literature, a monotone decay would say
the simpler content-free kernel suffices.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, f"{ROOT}/src/training/cnn")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RES, TEST_SETS  # noqa: E402

D = f"{ROOT}/data/utr_context"
ARM_LEN = {"base50": 50, "base150": 150, "ctxN": 550, "ctxK": 550, "ctxA": 550, "ctxShuf": 550,
           "ctxShuf2": 550, "ctxFar": 550}
ARM_DIR = {"ctxShuf": "ctx550_shuf", "ctxShuf2": "ctx550_shufkeep120"}
BASE = "base150"


def table(arm, s):
    return f"{D}/{ARM_DIR.get(arm, f'ctx{ARM_LEN[arm]}')}/{s}.tsv.gz"


def do_predict(arm, seed, sets):
    import torch
    from torch.utils.data import DataLoader
    import cnn_branches_mreseeker as M
    if M.MRE_LEN != ARM_LEN[arm]:
        sys.exit(f"ERROR: arm {arm} needs MRESEEKER_MRE_LEN={ARM_LEN[arm]}, got {M.MRE_LEN}")
    out = f"{D}/arms/{arm}/s{seed}"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = M._load_ckpt_model(f"{out}/cnn.pt", dev)
    for s in sets:
        f = f"{out}/pred_{s}.npy"
        if os.path.exists(f):
            print(f"  {s}: exists", flush=True)
            continue
        df = M._read_table(table(arm, s))
        ds = M.MiRNAInteractionDataset.from_df(df, has_labels=False,
                                               mre_col="gene_ctx", mirna_col="noncodingRNA")
        loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
        lg, _ = M.predict_logits(model, loader, dev)
        np.save(f, 1.0 / (1.0 + np.exp(-np.asarray(lg, dtype=np.float64))))
        print(f"  {s}: {len(lg)} rows -> {f}", flush=True)


def twin_auc(p, ip, jn):
    a, b = p[ip], p[jn]
    return float(np.mean((a > b) + 0.5 * (a == b))) if len(ip) else np.nan


def utr_groups(t):
    _, inv = np.unique(t, return_inverse=True)
    return np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])


def do_score(arms, seeds, nboot=200):
    from sklearn.metrics import average_precision_score, roc_auc_score
    rng = np.random.default_rng(7)
    rows, dl = [], []
    for s in TEST_SETS:
        d = pd.read_csv(table(BASE, s), sep="\t", usecols=["row", "gene", "label", "tid"])
        y = d.label.to_numpy()
        x = d.assign(i=np.arange(len(d)))
        pr = x[x.label == 1][["gene", "i", "tid"]].merge(x[x.label == 0][["gene", "i"]], on="gene",
                                                        suffixes=("_p", "_n"))
        ip, jn, ptid = pr.i_p.to_numpy(), pr.i_n.to_numpy(), pr.tid.to_numpy()
        P = {}
        for arm in arms:
            ps = [np.load(f"{D}/arms/{arm}/s{sd}/pred_{s}.npy")
                  for sd in seeds if os.path.exists(f"{D}/arms/{arm}/s{sd}/pred_{s}.npy")]
            if not ps:
                continue
            assert all(len(p) == len(d) for p in ps), f"{arm} {s}: prediction/table length mismatch"
            P[arm] = np.mean(ps, axis=0)          # seed-mean probability
            rows.append({"set": s, "arm": arm, "n_seeds": len(ps), "n": len(d), "n_pairs": len(ip),
                         "auprc": average_precision_score(y, P[arm]),
                         "auroc": roc_auc_score(y, P[arm]),
                         "twin_auc": twin_auc(P[arm], ip, jn)})
        if BASE not in P:
            continue
        G, gp = utr_groups(d.tid.to_numpy()), utr_groups(ptid)
        for arm in [a for a in P if a != BASE]:
            B, T = [], []
            for _ in range(nboot):
                k = np.concatenate([G[q] for q in rng.integers(len(G), size=len(G))])
                if y[k].min() == y[k].max():
                    continue
                B.append((average_precision_score(y[k], P[arm][k]) - average_precision_score(y[k], P[BASE][k]),
                          roc_auc_score(y[k], P[arm][k]) - roc_auc_score(y[k], P[BASE][k])))
            if len(ip) > 200:
                for _ in range(nboot):
                    sel = np.concatenate([gp[q] for q in rng.integers(len(gp), size=len(gp))])
                    T.append(twin_auc(P[arm], ip[sel], jn[sel]) - twin_auc(P[BASE], ip[sel], jn[sel]))
            r = {"set": s, "arm": arm}
            for j, nm in enumerate(("auprc", "auroc")):
                fn = average_precision_score if nm == "auprc" else roc_auc_score
                r[f"d_{nm}"] = fn(y, P[arm]) - fn(y, P[BASE])
                v = np.array([q[j] for q in B])
                r[f"d_{nm}_lo"], r[f"d_{nm}_hi"] = np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan,) * 2
            r["d_twin"] = twin_auc(P[arm], ip, jn) - twin_auc(P[BASE], ip, jn)
            v = np.array(T)
            r["d_twin_lo"], r["d_twin_hi"] = np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan,) * 2
            dl.append(r)
        print(f"{s}: {len(d)} rows, {len(ip)} twin pairs", flush=True)
    os.makedirs(RES, exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{RES}/arms_eval.tsv", sep="\t", index=False, float_format="%.5f")
    t = pd.DataFrame(dl)
    t.to_csv(f"{RES}/arms_deltas.tsv", sep="\t", index=False, float_format="%.5f")
    pd.set_option("display.width", 220)
    print("\n== absolute (seed-mean probability)")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    if len(t):
        show = t.copy()
        for k in ("auprc", "auroc", "twin"):
            show[k] = show.apply(lambda r: f"{r[f'd_{k}']:+.4f} [{r[f'd_{k}_lo']:+.4f},{r[f'd_{k}_hi']:+.4f}]",
                                 axis=1)
        print(f"\n== vs {BASE} (95% CI over 3'UTRs)")
        print(show[["set", "arm", "auprc", "auroc", "twin"]].to_string(index=False))


def do_bias(arm, seed):
    import torch
    import cnn_branches_mreseeker as M
    model, _ = M._load_ckpt_model(f"{D}/arms/{arm}/s{seed}/cnn.pt", torch.device("cpu"))
    a = model.seq_branch.anchored
    if not hasattr(a, "bias"):
        sys.exit(f"{arm} has ctx_mode='none': no distance bias to read.")
    d = torch.tensor([float(v) for v in (-500, -400, -300, -200, -150, -100, -60, -40, -24, -12, -4,
                                         4, 12, 24, 40, 60, 100, 150, 200, 300, 400, 500)])
    with torch.no_grad():
        b = a.bias(d).numpy()
    t = pd.DataFrame(b, columns=[f"head{h}" for h in range(b.shape[1])])
    t.insert(0, "d_nt", d.numpy())
    os.makedirs(RES, exist_ok=True)
    t.to_csv(f"{RES}/arms_bias_{arm}_s{seed}.tsv", sep="\t", index=False, float_format="%.4f")
    print(f"b(d) per head ({arm} s{seed}); negative d = 5' of the window")
    print(t.round(3).to_string(index=False))
    print("\nper head: the d (nt) with the highest bias, i.e. where it prefers to read")
    for h in range(b.shape[1]):
        print(f"  head{h}: peak at d={int(d[int(np.argmax(b[:, h]))])}, "
              f"range {b[:, h].min():+.2f}..{b[:, h].max():+.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["predict", "score", "bias"])
    ap.add_argument("--arm", default="ctxA")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arms", nargs="+", default=["base150", "ctxN", "ctxK", "ctxA", "ctxShuf"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--sets", nargs="+", default=TEST_SETS)
    a = ap.parse_args()
    if a.cmd == "predict":
        do_predict(a.arm, a.seed, a.sets)
    elif a.cmd == "score":
        do_score(a.arms, a.seeds)
    else:
        do_bias(a.arm, a.seed)


if __name__ == "__main__":
    main()
