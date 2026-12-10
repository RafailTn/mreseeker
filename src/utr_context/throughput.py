"""Measure training throughput, to size the arm plan.

    MRESEEKER_MRE_LEN=1050 python3 src/utr_context/throughput.py [--batch 256] [--rows 796059]

Three numbers, because they point at different fixes:
  gpu      forward+backward on synthetic batches already on the device: the compute ceiling.
  loader   the real DataLoader over the real table, no model: the input ceiling.
  both     the two together, i.e. what an epoch actually costs.
If gpu ~ both, the model is the bottleneck (cut rows, epochs or input length). If loader ~ both,
the fix is on the input side.

Also reports whether conservation is an input (it should be off) and how much of the tokenisation
cache is zero-filled conservation that nothing reads.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, f"{ROOT}/src/training/cnn")
import cnn_branches_mreseeker as M  # noqa: E402

ARCH = dict(seq_pairing="embed", pair_embed_dim=16, seq_pool="gem", seq_filters=64, seq_dim=128,
            n_conv_blocks=6, n_pool_blocks=4, block_pool="max")


def fmt(sec):
    return f"{sec / 60:.1f} min" if sec < 7200 else f"{sec / 3600:.2f} h"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--rows", type=int, default=796059)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--table", default=None)
    ap.add_argument("--ctx-mode", default="attn", dest="ctx_mode")
    a = ap.parse_args()
    L = M.MRE_LEN
    dev = torch.device("cuda")
    anchored = L > 200
    kw = dict(readout="anchored", win_len=50, ctx_mode=a.ctx_mode) if anchored else {}
    model = M.MRESeekerCNN(**ARCH, **kw).to(dev).train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    print(f"MRE_LEN={L}  batch={a.batch}  {'anchored/' + a.ctx_mode if anchored else 'global'}  "
          f"params={sum(p.numel() for p in model.parameters()) / 1e6:.3f}M")
    print(f"conservation an input? seq_cons_channels={model.seq_cons_channels} "
          f"(mode {model.seq_cons_mode!r}) -> {'YES' if model.seq_cons_channels else 'no, ignored'}")

    # --- gpu ceiling
    mi = torch.randint(0, 5, (a.batch, M.MAX_MIRNA), device=dev)
    ti = torch.randint(0, 5, (a.batch, L), device=dev)
    y = torch.randint(0, 2, (a.batch,), device=dev).float()
    lossf = torch.nn.BCEWithLogitsLoss()
    for _ in range(5):
        opt.zero_grad(); lossf(model(mi, ti), y).backward(); opt.step()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(a.iters):
        opt.zero_grad(); lossf(model(mi, ti), y).backward(); opt.step()
    torch.cuda.synchronize()
    per = (time.perf_counter() - t0) / a.iters
    nb = int(np.ceil(a.rows / a.batch))
    print(f"\ngpu     {per * 1000:7.1f} ms/batch -> {fmt(per * nb)} per epoch over {a.rows} rows "
          f"({nb} batches), peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")

    if not a.table:
        return
    ds = M.MiRNAInteractionDataset(a.table, mre_col="gene_ctx", mirna_col="noncodingRNA")
    zeros = int(ds.mre_cons.size + ds.mirna_cons.size)
    print(f"\ndataset {len(ds)} rows; conservation arrays {zeros * 4 / 2**30:.2f} GiB, "
          f"all zero: {not (ds.mre_cons.any() or ds.mirna_cons.any())} (allocated and cached even "
          f"though nothing reads them)")
    for nw in (4, 8):
        ld = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=nw, pin_memory=True,
                        persistent_workers=False)
        it = iter(ld)
        for _ in range(5):
            next(it)
        t0 = time.perf_counter(); n = 0
        for _ in range(a.iters):
            next(it); n += 1
        per_l = (time.perf_counter() - t0) / n
        print(f"loader  {per_l * 1000:7.1f} ms/batch (workers={nw}) -> {fmt(per_l * nb)} per epoch")

    ld = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=8, pin_memory=True)
    it = iter(ld)
    for _ in range(3):
        next(it)
    torch.cuda.synchronize(); t0 = time.perf_counter(); n = 0
    for _ in range(a.iters):
        b = next(it)
        mi_, ti_, lab = b[0].to(dev, non_blocking=True), b[1].to(dev, non_blocking=True), b[-1]
        opt.zero_grad()
        lossf(model(mi_, ti_), lab.float().to(dev)).backward()
        opt.step(); n += 1
    torch.cuda.synchronize()
    per_b = (time.perf_counter() - t0) / n
    print(f"both    {per_b * 1000:7.1f} ms/batch -> {fmt(per_b * nb)} per epoch  <- the real cost")


if __name__ == "__main__":
    main()
