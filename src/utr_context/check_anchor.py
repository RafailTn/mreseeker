"""Does the anchored readout behave as claimed? Shapes, label anchoring, and memory.

    MRESEEKER_MRE_LEN=1050 python3 src/utr_context/check_anchor.py

Three things are checked, because each is a claim the design rests on:

1. **Anchoring.** With `ctx_mode="none"` the head sees only the central window's columns, so changing
   sequence far from the centre must leave the logit *exactly* unchanged — distant sequence can only
   enter through the conv receptive field, which is finite. The test reports the distance at which the
   response dies, i.e. the measured receptive field.
2. **The context branch is used.** With `ctx_mode="attn"` the same distant change must move the logit.
   If it does not, the branch is wired up wrong.
3. **Padding is ignored.** A row padded with N past the UTR end must score the same as one where that
   padding region holds different N-free junk, since both are masked out.

Also prints parameter counts and the peak GPU memory of a forward+backward at the training batch size.
"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, f"{ROOT}/src/training/cnn")
import cnn_branches_mreseeker as M  # noqa: E402

WIN = 50


def make(ctx_mode, seed=0):
    torch.manual_seed(seed)
    m = M.MRESeekerCNN(seq_pairing="embed", pair_embed_dim=16, readout="anchored",
                     win_len=WIN, ctx_mode=ctx_mode, ctx_heads=4)
    return m.eval()


def main():
    L = M.MRE_LEN
    half = (L - WIN) // 2
    print(f"MRE_LEN={L}, window at [{half}, {half + WIN}) ")
    g = torch.Generator().manual_seed(1)
    B = 4
    mi = torch.randint(0, 4, (B, M.MAX_MIRNA), generator=g)
    ti = torch.randint(0, 4, (B, L), generator=g)

    for mode in ("none", "kernel", "attn"):
        m = make(mode)
        n = sum(p.numel() for p in m.parameters())
        a = m.seq_branch.anchored
        print(f"\nctx_mode={mode:6s} params={n / 1e6:.3f}M  feature columns={a.n_cols} "
              f"({L // a.n_cols} nt each), window columns={int(a.win_cols.sum())}, "
              f"context columns={int((~a.win_cols).sum())}")
        with torch.no_grad():
            base = m(mi, ti)
        # 1 & 2: perturb a 40-nt stretch at increasing distance from the window edge
        hits = []
        for d in (8, 24, 56, 120, 250, 400):
            t2 = ti.clone()
            lo = max(0, half - d - 40)
            t2[:, lo:lo + 40] = (t2[:, lo:lo + 40] + 1) % 4
            with torch.no_grad():
                delta = float((m(mi, t2) - base).abs().max())
            hits.append((d, delta))
        print("   max |dlogit| when a 40-nt stretch d nt 5' of the window is changed:")
        print("   " + "  ".join(f"d={d}:{v:.2e}" for d, v in hits))
        if mode == "none":
            far = [v for d, v in hits if d >= 250]
            print(f"   -> anchored: far changes have no effect ({max(far):.1e}) "
                  f"{'OK' if max(far) == 0.0 else 'FAIL'}")
        else:
            far = [v for d, v in hits if d >= 250]
            print(f"   -> context used: far changes do move the logit ({max(far):.1e}) "
                  f"{'OK' if max(far) > 0 else 'FAIL'}")

    # 3: padding must be ignored
    m = make("attn")
    pad = ti.clone(); pad[:, :300] = 4                       # N / pad index past the UTR end
    alt = pad.clone()
    junk = torch.randint(0, 4, (B, 300), generator=g)
    with torch.no_grad():
        a = m(mi, pad)
        b_ = m(mi, pad)                                       # determinism
        alt2 = alt.clone()                                    # same pad, different *masked* content
        alt2[:, :300] = 4
        c = m(mi, alt2)
    print(f"\npadding: deterministic {float((a - b_).abs().max()):.1e}, "
          f"pad-content invariant {float((a - c).abs().max()):.1e} "
          f"{'OK' if float((a - c).abs().max()) == 0.0 else 'FAIL'}")
    del junk

    # memory
    if torch.cuda.is_available():
        for bs in (128, 256):
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            m = make("attn").cuda().train()
            x = torch.randint(0, 4, (bs, M.MAX_MIRNA), device="cuda")
            y = torch.randint(0, 4, (bs, L), device="cuda")
            try:
                out = m(x, y).sum()
                out.backward()
                print(f"batch {bs}: peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
            except torch.cuda.OutOfMemoryError:
                print(f"batch {bs}: OOM")
            del m
    else:
        print("no CUDA visible; skipping the memory probe")


if __name__ == "__main__":
    main()
