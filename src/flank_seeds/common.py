"""Shared paths and seed rules for src/flank_seeds."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CNN_SRC = f"{ROOT}/src/cnn"                          # build_mre150.py
EXT = f"{ROOT}/data/external"                        # filled by fetch_data.sh
GENOME = os.environ.get("GRCH38_FA", f"{EXT}/genome/Homo_sapiens.GRCh38.dna.primary_assembly.fa")
MIRBENCH = os.environ.get("MIRBENCH_DIR", f"{ROOT}/data/mirbench_v7")
HYB = os.environ.get("HYBRIDETECTOR_DIR", f"{EXT}/hybridetector")
MRE150 = os.environ.get("MRE150_DIR", f"{ROOT}/data/mre150")               # build_mre150.py output (gene150)
WINDOWS = os.environ.get("WINDOWS_DIR", f"{ROOT}/data/relabel/noise/eval_win_v2")   # occupancy / mixing windows
RES = os.environ.get("FLANK_RESULTS", f"{ROOT}/results/flank_seeds")
NPROC = min(32, os.cpu_count() or 1)

RCT = str.maketrans("ACGTN", "TGCAN")
rc = lambda s: s.translate(RCT)[::-1]


def norm(s):
    return s.astype(str).str.upper().str.replace("U", "T")


def site_class(t, m):
    """best canonical site of miRNA m (5'->3', DNA letters) in target t (mRNA sense), first match wins"""
    m8, m7, off = rc(m[1:8]), rc(m[1:7]), rc(m[2:8])
    if m8 + "A" in t:
        return "8mer"
    if m8 in t:
        return "7mer-m8"
    if m7 + "A" in t:
        return "7mer-A1"
    if m7 in t:
        return "6mer"
    if off in t:
        return "offset-6mer"
    return "noncanonical"


def has_seed(t, m):
    return site_class(t, m) != "noncanonical"


def seed_stratum(g50, g150, g300, m):
    """where the seed lies: the innermost window that holds a canonical site of m"""
    return ("core" if has_seed(g50, m) else "flank150" if has_seed(g150, m)
            else "flank300" if has_seed(g300, m) else "noseed300")
