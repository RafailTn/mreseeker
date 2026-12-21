#!/usr/bin/env python3
"""Export an MRESeeker checkpoint to ONNX for the browser app.

The web app runs the model client-side through onnxruntime-web, so the checkpoint has to
leave PyTorch. This is a straight graph export, not a reimplementation: everything the
model does to turn two index vectors into a probability -- the pair embedding lookup, the
helical-register shift, the conv stack, GeM pooling, the classifier -- is captured from
``MRESeekerCNN.forward`` itself, so the browser cannot drift from ``predict_cnn.py``.

Two things are folded into the graph that ``predict_cnn.py`` does outside it:

* the final sigmoid, so the app's output is already ``interaction_probability``;
* nothing else -- in particular no thresholding, which stays a UI choice.

The exported graph's only inputs are the int32 index vectors (B, 30) and (B, 50) that
``_encode_seqs`` produces (A=0 C=1 G=2 U/T=3, anything else 4 = pad). The conservation
inputs ``cm``/``ct`` are not exported: this checkpoint is sequence-only
(``seq_cons_channels`` absent from its ``model_args``), and the export asserts that.

    python3 src/webapp/export_onnx.py                  # -> docs/mreseeker.onnx

Verification: the script scores random index vectors with PyTorch and, if onnxruntime is
importable, with the exported graph, and aborts if they disagree by more than --tol. It
also re-checks at a second batch size, which is what catches a dynamic-axis mistake --
a graph frozen at the export batch size would still pass a single-shape test and then
silently mis-score every real scan.
"""
from __future__ import annotations

import argparse
import base64
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src" / "training" / "cnn"))

from cnn_branches_mreseeker import (          # noqa: E402
    _load_ckpt_model, MAX_MIRNA, MRE_LEN,
)


class ProbWrapper(torch.nn.Module):
    """``MRESeekerCNN`` with the sigmoid folded in, and only the two index inputs."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, mirna_idx: torch.Tensor, mre_idx: torch.Tensor) -> torch.Tensor:
        # int32 in, so the browser can feed Int32Array instead of converting every index
        # to a BigInt; the model itself indexes with .long() internally.
        return torch.sigmoid(self.model(mirna_idx.long(), mre_idx.long()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=str(ROOT / "cnn_checkpoints" / "mreseeker.pt"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "mreseeker.onnx"))
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--tol", type=float, default=1e-5)
    a = ap.parse_args()

    dev = torch.device("cpu")
    model, ckpt = _load_ckpt_model(a.checkpoint, dev)
    model.eval()
    margs = dict(ckpt["model_args"])
    if margs.get("seq_cons_channels"):
        print("ERROR: checkpoint uses --seq-cons-channels; the app has no conservation "
              "data to feed it. Export a sequence-only checkpoint.", file=sys.stderr)
        return 1
    print(f"checkpoint: {a.checkpoint}")
    print(f"  epoch {ckpt.get('epoch')}  pairing={margs.get('seq_pairing')} "
          f"pool={margs.get('seq_pool')} filters={margs.get('seq_filters')}")

    wrapper = ProbWrapper(model).eval()
    rng = np.random.default_rng(0)

    def rand_batch(n: int):
        return (torch.from_numpy(rng.integers(0, 5, (n, MAX_MIRNA)).astype(np.int32)),
                torch.from_numpy(rng.integers(0, 5, (n, MRE_LEN)).astype(np.int32)))

    mi, ti = rand_batch(8)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper, (mi, ti), str(out),
        input_names=["mirna_idx", "mre_idx"], output_names=["prob"],
        dynamic_axes={"mirna_idx": {0: "batch"},
                      "mre_idx":   {0: "batch"},
                      "prob":      {0: "batch"}},
        opset_version=a.opset, dynamo=False,
    )
    print(f"wrote {out} ({out.stat().st_size/1e6:.2f} MB)")
    # Fallback form for hosts that serve no .onnx extension (the claude.ai artifact host
    # is one): the page fetches base64 and hands the bytes to InferenceSession.create().
    # Costs 33% (2.3 -> 3.1 MB). GitHub Pages serves the .onnx directly and the worker
    # prefers it, so this copy is not tracked in git.
    b64 = out.with_name(out.stem + ".onnx.b64.txt")
    b64.write_text(base64.b64encode(out.read_bytes()).decode("ascii"))
    print(f"wrote {b64} ({b64.stat().st_size/1e6:.2f} MB)")

    try:
        import onnxruntime as ort           # noqa: PLC0415
    except ImportError:
        print("onnxruntime not installed -- graph written but NOT verified.\n"
              "  pip install onnxruntime, then re-run, before shipping this file.")
        return 0

    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    worst = 0.0
    for n in (8, 1, 3, 37):                 # several batch sizes: checks the dynamic axis
        mi, ti = rand_batch(n)
        with torch.no_grad():
            ref = wrapper(mi, ti).numpy().ravel()
        got = sess.run(None, {"mirna_idx": mi.numpy(),
                              "mre_idx": ti.numpy()})[0].ravel()
        d = float(np.abs(ref - got).max())
        worst = max(worst, d)
        print(f"  batch {n:3d}: max |torch - onnx| = {d:.3e}")
    if worst > a.tol:
        print(f"FAILED: disagreement {worst:.3e} exceeds --tol {a.tol:.1e}", file=sys.stderr)
        return 1
    print(f"OK: PyTorch and ONNX agree to {worst:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
