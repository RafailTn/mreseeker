"""Does forward-only occlusion reproduce Integrated Gradients well enough to decode the
same duplex?  (Answer, for this checkpoint: no.  See src/webapp/README.md.)

The browser cannot run Integrated Gradients: onnxruntime-web has no autograd, so an
in-page attribution map has to come from forward passes alone -- per-cell occlusion,
1500 extra forwards per window.  This script asks whether that surrogate is faithful.

Reports, over a stratified sample of windows:
  * per-cell correlation of the two attribution maps
  * whether decode_duplex returns the IDENTICAL duplex from each  <- the metric that matters
  * whether classify_duplex gives the same binding-type label
all split by canonical seed class, since that is where the two could plausibly diverge.
"""
import argparse, json, os, sys, time, pathlib
import numpy as np, torch
ROOT = pathlib.Path("/mnt/raid1/rafail/mreseeker_cnn")
sys.path.insert(0, str(ROOT/"src"/"training"/"cnn")); sys.path.insert(0, str(ROOT/"src"/"viral"))
from cnn_branches_mreseeker import _load_ckpt_model, _ig_attribution, _encode_seqs, MAX_MIRNA, MRE_LEN
from duplex_decode import decode_duplex, classify_duplex
from sites import best_site

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=160)
ap.add_argument("--out", default="occ_vs_ig.csv")
ap.add_argument("--ig-steps", type=int, default=64)
ap.add_argument("--lam", type=float, default=3.0)
ap.add_argument("--occ-chunk", type=int, default=500)
a = ap.parse_args()

dev = torch.device("cpu")
model, _ = _load_ckpt_model(ROOT/"cnn_checkpoints"/"mreseeker.pt", dev); model.eval()

D = ROOT/"docs"/"data"
g = json.loads((D/"genes.json").read_text()); blob = (D/"utr3.bin").read_bytes()
mirnas = json.loads((D/"mirnas.json").read_text())["mirna"]
def utr_of(sym):
    i = g["symbol"].index(sym); off, n = g["offset"][i], g["length"][i]
    return "".join("ACGT"[(blob[(off+k)>>2] >> (6-2*((off+k)&3)))&3] for k in range(n))

# A spread of miRNAs (human + viral) over a spread of genes, so the sample is not one
# miRNA's idiosyncrasies. Viral ones matter: their seeds are outside the training set.
MIRS = [("hsa-let-7a-5p", mirnas["hsa-let-7a-5p"][0]), ("hsa-miR-155-5p", mirnas["hsa-miR-155-5p"][0]),
        ("hsa-miR-21-5p", mirnas["hsa-miR-21-5p"][0]), ("hsa-miR-34a-5p", mirnas["hsa-miR-34a-5p"][0]),
        ("hcmv-miR-UL112-3p", "AAGUGACGGUGAGAUCCAGGCU"), ("bkv-miR-B1-3p", "UGCUUGAUCCAUGUCCAGAGUC")]
GENES = ["HMGA2", "SOCS1", "PDCD4", "SIRT1", "MICB", "ULBP3", "CDKN1A", "BAK1"]

rng = np.random.default_rng(0)
cands = []
for mname, mseq in MIRS:
    for sym in GENES:
        try: u = utr_of(sym)
        except ValueError: continue
        for s in range(0, len(u)-MRE_LEN+1, 50):
            cands.append((mname, mseq, sym, s, u[s:s+MRE_LEN]))
rng.shuffle(cands)

# Stratify by seed class so "none" is not swamped by canonical windows.
by_cls = {}
for c in cands:
    k = best_site(c[4], c[1])
    by_cls.setdefault(k, []).append(c)
per = max(1, a.n // max(1, len(by_cls)))
sample = []
for k, v in by_cls.items():
    sample += v[:per]
sample = sample[:a.n]
print(f"sampled {len(sample)} windows; seed classes: "
      f"{ {k: sum(1 for c in sample if best_site(c[4], c[1])==k) for k in by_cls} }\n", flush=True)

rows = []
t0 = time.time()
for idx, (mname, mseq, sym, pos, win) in enumerate(sample):
    mi = _encode_seqs([mseq], MAX_MIRNA).astype(np.int64)
    ti = _encode_seqs([win], MRE_LEN).astype(np.int64)
    mt, tt = torch.from_numpy(mi), torch.from_numpy(ti)
    with torch.no_grad():
        wc = model.build_pair_matrix(mt, tt)
        base = float(model.logits_from_matrix(wc)[0])
    ig = _ig_attribution(model, wc, steps=a.ig_steps).sum(1).numpy()

    occ = np.zeros((MAX_MIRNA, MRE_LEN))
    cells = [(p, q) for p in range(MAX_MIRNA) for q in range(MRE_LEN)]
    with torch.no_grad():
        for c0 in range(0, len(cells), a.occ_chunk):
            ch = cells[c0:c0+a.occ_chunk]
            b = wc.repeat(len(ch), 1, 1, 1).clone()
            for k, (p, q) in enumerate(ch): b[k, :, p, q] = 0.0
            lg = model.logits_from_matrix(b).numpy()
            for k, (p, q) in enumerate(ch): occ[p, q] = base - lg[k]

    m = (mi[0] < 4)[:, None] & (ti[0] < 4)[None, :]
    x, y = ig[0][m], occ[m]
    pear = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else np.nan
    spear = float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1])

    dj_i, k_i, tb_i = decode_duplex(mi, ti, ig, lam=a.lam)
    dj_o, k_o, tb_o = decode_duplex(mi, ti, occ[None], lam=a.lam)
    dj_0, k_0, tb_0 = decode_duplex(mi, ti, np.zeros_like(ig), lam=0.0)
    same = bool((dj_i == dj_o).all() and (k_i == k_o).all() and (tb_i == tb_o).all())
    same0 = bool((dj_i == dj_0).all() and (k_i == k_0).all() and (tb_i == tb_0).all())
    lab_i = classify_duplex(mi[0], ti[0], dj_i[0], k_i[0], tb_i[0])
    lab_o = classify_duplex(mi[0], ti[0], dj_o[0], k_o[0], tb_o[0])
    pr_i = set(np.flatnonzero((k_i[0] >= 1) & (k_i[0] <= 3)).tolist())
    pr_o = set(np.flatnonzero((k_o[0] >= 1) & (k_o[0] <= 3)).tolist())
    jac = len(pr_i & pr_o) / max(1, len(pr_i | pr_o))

    rows.append(dict(mirna=mname, gene=sym, pos=pos, seed=best_site(win, mseq),
                     prob=1/(1+np.exp(-base)), pearson=pear, spearman=spear,
                     duplex_same=same, duplex_same_as_lam0=same0,
                     label_same=(lab_i == lab_o), jaccard=jac,
                     label_ig=lab_i, label_occ=lab_o))
    if (idx+1) % 20 == 0:
        el = time.time()-t0
        print(f"  {idx+1}/{len(sample)}  ({el:.0f}s, {el/(idx+1):.1f}s/window)", flush=True)

import pandas as pd
df = pd.DataFrame(rows)
df.to_csv(a.out, index=False)
print(f"\n=== OVERALL (n={len(df)}) ===")
print(f"  pearson(IG, occlusion):  mean {df.pearson.mean():.4f}  median {df.pearson.median():.4f}  min {df.pearson.min():.4f}")
print(f"  spearman:                mean {df.spearman.mean():.4f}  median {df.spearman.median():.4f}  min {df.spearman.min():.4f}")
print(f"  IDENTICAL decoded duplex:    {df.duplex_same.mean()*100:.1f}%  ({df.duplex_same.sum()}/{len(df)})")
print(f"  same binding-type label:     {df.label_same.mean()*100:.1f}%")
print(f"  paired-position Jaccard:     mean {df.jaccard.mean():.4f}  min {df.jaccard.min():.4f}")
print(f"  (reference) IG duplex == pure-sequence lam=0 duplex: {df.duplex_same_as_lam0.mean()*100:.1f}%")
print(f"\n=== BY SEED CLASS ===")
print(f"{'seed':10s} {'n':>4s} {'pearson':>8s} {'duplex==':>9s} {'label==':>8s} {'jaccard':>8s}")
for k, sub in df.groupby("seed"):
    print(f"{k:10s} {len(sub):4d} {sub.pearson.mean():8.4f} {sub.duplex_same.mean()*100:8.1f}% "
          f"{sub.label_same.mean()*100:7.1f}% {sub.jaccard.mean():8.4f}")
print(f"\nwrote {a.out}")
