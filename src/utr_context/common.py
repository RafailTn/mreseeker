"""Shared paths, set list and seed-site rules for src/utr_context."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GTF = os.environ.get("GENCODE_GTF", "/mnt/raid1/rafail/aluaca/ref/gencode.v47.primary_assembly.annotation.gtf.gz")
GENOME = os.environ.get("GRCH38_FA", "/mnt/raid1/rafail/Hybridetector_pipeline/external/HybriDetector/DBs/"
                                     "Homo_sapiens.GRCh38.dna.primary_assembly.fa")   # Ensembl names (1, 2, .., MT)
STRATA = f"{ROOT}/data/seedless/strata"            # row-aligned with the N2X pred_<set>.npy; has p150
N2X = [f"{ROOT}/data/recentre50/arms/N2X/s{s}" for s in (42, 43, 44)]
OCC = f"{ROOT}/data/relabel/noise/eval_win_v2/50/occupancy.tsv"   # Expt8 occupancy windows (row-aligned with pred_occupancy)
DATA = f"{ROOT}/data/utr_context"
RES = f"{ROOT}/results/utr_context"
NPROC = min(32, os.cpu_count() or 1)

TRAIN_SET = "manakov_train_nochr2"                 # CNN training rows
FIT_SET = "manakov_val_chr2"                       # never trained on by N2X or the 150-nt base;
                                                   # also the CNN validation split
TEST_SETS = ["manakov_test", "manakov_leftout", "gse304955", "gse263552", "gse180129_HSPC",
             "gse180129_Kasumi1", "hejret_test", "klimentova_test"]
WIN = 50                                           # central window = the label

RCT = str.maketrans("ACGTN", "TGCAN")
rc = lambda s: s.translate(RCT)[::-1]


def dna(s):
    return str(s).upper().replace("U", "T")


def sites(t, m):
    """All canonical seed sites of miRNA m (5'->3', DNA) in target t (mRNA sense, DNA).

    Returns a list of (lo, hi, kind): span [lo, hi) in t and kind in {8mer, 7mer-m8, 7mer-A1, 6mer}.
    Every one of these contains the 6mer pairing miRNA nt 2-7, so they are found from that core:
    the nt 5' of it pairs with miRNA nt 8, the nt 3' of it is the A1 position.
    """
    k6 = rc(m[1:7])
    p8 = rc(m[7])
    out, j = [], t.find(k6)
    while j >= 0:
        m8 = j > 0 and t[j - 1] == p8
        a1 = j + 6 < len(t) and t[j + 6] == "A"
        kind = "8mer" if (m8 and a1) else "7mer-m8" if m8 else "7mer-A1" if a1 else "6mer"
        out.append((j - (1 if m8 else 0), j + 6 + (1 if a1 else 0), kind))
        j = t.find(k6, j + 1)
    return out
