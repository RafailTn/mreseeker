#!/usr/bin/env python3
"""Compute the browser app's self-test fixture with the repo's own inference path.

The app reimplements, in JavaScript, two things this repo already does in Python: cutting
50-nt windows out of a 3'UTR (``src/viral/eval_transcript.py:tile``) and encoding
sequences to nucleotide indices (``cnn_branches_mreseeker._encode_seqs``). Either could
drift -- an off-by-one in the tiling, a T/U slip, a truncation at the wrong end -- and
nothing on screen would look wrong. The app would simply score sequence that is not the
sequence it names.

So this script scans a handful of (miRNA, gene) pairs **through
``src/cnn/predict_cnn.py:score_dataframe``**, the same function a user gets from the
command line, and writes every window probability to ``expected.json``. The app's
self-test re-runs those exact pairs in the browser and reports the largest disagreement.
Agreement to ~1e-5 means the ONNX graph, the 2-bit unpacking, the tiling and the encoder
all match the Python pipeline; a disagreement localises to whichever of them changed.

Note this reads the *packed database* the app ships, not the genome, so a packing bug
shows up here too.

    python3 src/webapp/make_expected.py      # after build_utr_db.py and export_onnx.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src" / "cnn"))

from predict_cnn import score_dataframe      # noqa: E402

WIN = 50
STRIDE = 25          # eval_transcript.py's default: 50% overlap
# Deliberately mixed: well-studied miRNAs, a mix of 3'UTR lengths, and one pair whose
# gene is near the short end so the "fewer windows than stride implies" path is covered.
PAIRS = [
    ("hsa-miR-155-5p", "SOCS1"),
    ("hsa-miR-21-5p",  "PDCD4"),
    ("hsa-let-7a-5p",  "HMGA2"),
    ("hsa-miR-122-5p", "CAT1"),       # absent on purpose: exercises the not-found path
    ("hsa-miR-34a-5p", "SIRT1"),
    ("hsa-miR-125b-5p", "BAK1"),
    ("hsa-miR-17-5p",  "CDKN1A"),
    ("hsa-miR-1-3p",   "HDAC4"),
]


def unpack(blob: bytes, off: int, length: int) -> str:
    out = bytearray(length)
    for k in range(length):
        i = off + k
        out[k] = ord("ACGT"[(blob[i >> 2] >> (6 - 2 * (i & 3))) & 3])
    return out.decode()


def tile(seq: str, stride: int) -> list[int]:
    """Window start offsets -- identical to eval_transcript.tile()."""
    if len(seq) < WIN:
        return []
    starts = list(range(0, len(seq) - WIN + 1, stride))
    if starts[-1] != len(seq) - WIN:
        starts.append(len(seq) - WIN)
    return starts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    pub = ROOT / "docs"
    ap.add_argument("--data", default=str(pub / "data"))
    ap.add_argument("--checkpoint", default=str(ROOT / "cnn_checkpoints" / "mreseeker.pt"))
    ap.add_argument("--out", default=str(pub / "data" / "expected.json"))
    a = ap.parse_args()

    data = Path(a.data)
    genes = json.loads((data / "genes.json").read_text())
    mirnas = json.loads((data / "mirnas.json").read_text())["mirna"]
    blob = (data / "utr3.bin").read_bytes()
    by_sym = {s: i for i, s in enumerate(genes["symbol"])}

    rows, meta = [], []
    for mir, sym in PAIRS:
        if mir not in mirnas:
            print(f"  skip {mir}: not in miRBase table")
            continue
        if sym not in by_sym:
            print(f"  skip {sym}: not in the gene database (expected for CAT1)")
            continue
        i = by_sym[sym]
        utr = unpack(blob, genes["offset"][i], genes["length"][i])
        starts = tile(utr, STRIDE)
        for s in starts:
            rows.append({"mirna_sequence": mirnas[mir][0],
                         "mre_sequence": utr[s:s + WIN]})
        meta.append({"mirna": mir, "gene": sym, "enst": genes["enst"][i],
                     "utr_length": len(utr), "starts": starts})
        print(f"  {mir} x {sym}: {len(utr)} nt -> {len(starts)} windows")

    df = pd.DataFrame(rows)
    print(f"scoring {len(df)} windows through predict_cnn.score_dataframe ...")
    # no-dedup semantics: every window is scored, even if two windows coincide
    scored, ckpt = score_dataframe(a.checkpoint, df, device="cpu", num_workers=0)
    probs = scored["interaction_probability"].tolist()

    k = 0
    for m in meta:
        n = len(m["starts"])
        m["probs"] = [round(float(p), 6) for p in probs[k:k + n]]
        k += n
    assert k == len(probs), (k, len(probs))

    out = {"win": WIN, "stride": STRIDE,
           "checkpoint": Path(a.checkpoint).name,
           "epoch": ckpt.get("epoch"),
           "source": "src/cnn/predict_cnn.py:score_dataframe",
           "pairs": meta}
    Path(a.out).write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {a.out} ({Path(a.out).stat().st_size/1e3:.0f} KB, "
          f"{len(meta)} pairs, {len(probs)} windows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
