"""Do existing checkpoints still load and score *identically* after the context-branch edit?

    MRESEEKER_MRE_LEN=<len> python3 src/utr_context/check_compat.py <ckpt> <reference_module.py>

Loads the checkpoint twice — once with the current `cnn_branches_mreseeker.py`, once with a copy of
the file from before the edit — and compares logits on the same fixed random input. Anything other
than a bitwise-identical result means the edit changed existing behaviour, which the
`readout="global"` default is there to prevent (CLAUDE.md: a parameter-free knob leaves no trace in
the state_dict, so the `setdefault` must be the *old* behaviour).
"""
import importlib.util
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, f"{ROOT}/src/training/cnn")   # the module imports binding_types from there


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def main():
    ckpt_path, ref_path = sys.argv[1], sys.argv[2]
    cur = load_module("src/training/cnn/cnn_branches_mreseeker.py", "cnn_cur")
    ref = load_module(ref_path, "cnn_ref")
    assert cur.MRE_LEN == ref.MRE_LEN, "both modules must see the same MRESEEKER_MRE_LEN"
    dev = torch.device("cpu")

    g = torch.Generator().manual_seed(0)
    B = 8
    mi = torch.randint(0, 5, (B, cur.MAX_MIRNA), generator=g)
    ti = torch.randint(0, 5, (B, cur.MRE_LEN), generator=g)

    outs, nkeys = {}, {}
    for tag, mod in (("current", cur), ("reference", ref)):
        model, ck = mod._load_ckpt_model(ckpt_path, dev)
        model.eval()
        with torch.no_grad():
            outs[tag] = model(mi, ti).numpy()
        nkeys[tag] = len(model.state_dict())
    same = np.array_equal(outs["current"], outs["reference"])
    dmax = float(np.max(np.abs(outs["current"] - outs["reference"])))
    print(f"{os.path.basename(ckpt_path):42s} mre_len={cur.MRE_LEN:5d} "
          f"state_dict keys {nkeys['current']}/{nkeys['reference']}  "
          f"max|delta|={dmax:.3e}  {'IDENTICAL' if same else 'DIFFERS'}")
    sys.exit(0 if same and nkeys["current"] == nkeys["reference"] else 1)


if __name__ == "__main__":
    main()
