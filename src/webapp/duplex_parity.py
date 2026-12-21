"""Dump decode_duplex/classify_duplex reference outputs, then check docs/duplex.js
against them with:

    python3 src/webapp/duplex_parity.py cases.json
    node src/webapp/duplex_parity.mjs cases.json

docs/duplex.js re-implements src/training/cnn/duplex_decode.py in JavaScript so the page
can decode a duplex without a server.  Two implementations of the same DP will agree on
easy cases and part company on ties and bulges, with nothing on screen to say which is
right -- so they are compared directly.  Attribution maps here are random on purpose:
the decoder does not care where a map came from, and random maps drive the bulge and
tie-break branches far harder than real attribution does.

NOTE: dump at full precision.  Rounding the maps in the JSON flips exact ties in the DP
and produces spurious mismatches (it cost an hour once).
"""
import json, sys, pathlib
import numpy as np
ROOT = pathlib.Path("/mnt/raid1/rafail/mreseeker_cnn")
sys.path.insert(0, str(ROOT/"src"/"training"/"cnn")); sys.path.insert(0, str(ROOT/"src"/"viral"))
from cnn_branches_mreseeker import _encode_seqs, MAX_MIRNA, MRE_LEN
from duplex_decode import decode_duplex, classify_duplex, render_duplex

D = ROOT/"docs"/"data"
g = json.loads((D/"genes.json").read_text()); blob = (D/"utr3.bin").read_bytes()
mirnas = json.loads((D/"mirnas.json").read_text())["mirna"]
def utr_of(sym):
    i = g["symbol"].index(sym); off, n = g["offset"][i], g["length"][i]
    return "".join("ACGT"[(blob[(off+k)>>2] >> (6-2*((off+k)&3)))&3] for k in range(n))

rng = np.random.default_rng(7)
mir_names = ["hsa-let-7a-5p","hsa-miR-155-5p","hsa-miR-21-5p","hsa-miR-1-3p","hsa-miR-34a-5p"]
mir_seqs = [mirnas[n][0] for n in mir_names] + [
    "AAGUGACGGUGAGAUCCAGGCU", "UGCUUGAUCCAUGUCCAGAGUC",     # viral
    "ACGUACGUACGUACGUACGU",                                   # synthetic
    "AAAAAAAAAAAAAAAAAAAAAA", "GCGCGCGCGCGCGCGCGCGCGC"]      # degenerate edges
genes = ["HMGA2","MICB","ULBP3","SOCS1","PDCD4","CDKN1A"]
wins = []
for sym in genes:
    u = utr_of(sym)
    for _ in range(8):
        s = int(rng.integers(0, len(u)-MRE_LEN))
        wins.append(u[s:s+MRE_LEN])
wins.append("A"*50); wins.append("ACGT"*12+"AC")
# NOTE: a window with a leading/interior N is deliberately NOT included -- it makes
# render_duplex itself raise IndexError (4-letter alphabet, pad index 4). The JS port
# renders such a case as N; there is no Python reference to compare against.

cases = []
for mseq in mir_seqs:
    for win in wins:
        mi = _encode_seqs([mseq], MAX_MIRNA).astype(np.int64)
        ti = _encode_seqs([win], MRE_LEN).astype(np.int64)
        for lam, kind_attr in [(0.0, "zeros"), (3.0, "random"), (3.0, "sparse"), (1.0, "random")]:
            if kind_attr == "zeros":
                attr = np.zeros((1, MAX_MIRNA, MRE_LEN))
            elif kind_attr == "random":
                attr = rng.normal(0, rng.choice([0.001, 0.1, 10.0]), (1, MAX_MIRNA, MRE_LEN))
            else:                                  # sparse: a few strong cells
                attr = np.zeros((1, MAX_MIRNA, MRE_LEN))
                for _ in range(12):
                    attr[0, rng.integers(0, MAX_MIRNA), rng.integers(0, MRE_LEN)] = rng.normal(0, 5)
            mre_j, k, tb = decode_duplex(mi, ti, attr, lam=lam)
            cases.append({
                "mi": mi[0].tolist(), "ti": ti[0].tolist(),
                "attr": attr[0].tolist(), "lam": lam,   # full precision: rounding flips exact ties
                "mre_j": mre_j[0].tolist(), "kind": k[0].tolist(),
                "tbulge": tb[0].astype(int).tolist(),
                "label": classify_duplex(mi[0], ti[0], mre_j[0], k[0], tb[0]),
                "render": render_duplex(mi[0], ti[0], mre_j[0], k[0], tb[0]),
            })
out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "duplex_cases.json")
out.write_text(json.dumps(cases))
print(f"wrote {len(cases)} cases, {out.stat().st_size/1e6:.1f} MB")
