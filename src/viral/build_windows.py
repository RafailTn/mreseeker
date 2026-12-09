#!/usr/bin/env python3
"""TarBase viral MREs -> 50-nt windows in the repo's standard evaluation schema.

Reads ``data/viral/tarbase_viral_sites.tsv`` (from ``fetch_tarbase_viral.py``), keeps
the chimera-derived (qCLASH) rows, de-duplicates to unique MREs, and cuts a 50-nt
window out of hg38 centred on each one.

Output is the exact four-column schema every benchmark script in this repo expects --
``gene`` (50-nt window, mRNA sense, DNA), ``noncodingRNA``, ``noncodingRNA_fam``,
``label`` -- so the miRBench predictors and ``src/cnn/predict_cnn.py`` both run on it
unchanged. All provenance goes to a row-aligned sidecar instead of extra columns.

    bash src/viral/fetch_data.sh
    python3 src/viral/build_windows.py

Validity gates
--------------
A wrong coordinate or strand convention would surface as a low model score and be
mistaken for a biological result, so two gates run before anything is written
(``src/viral/gates.py``):

1. **Gene containment** (hard, ``--gate-containment``): does each MRE fall inside the
   GENCODE span of the gene TarBase assigns it to? This tests the genome build, the
   chromosome naming and the coordinate base at once, without assuming anything about
   binding.
2. **Seed enrichment** (``--gate-enrichment``): canonical-site rate for the true miRNA
   against the same windows scored with shuffled miRNAs.

An *absolute* seed-site rate is deliberately not used as a gate. Manakov's own positives
reach only 0.37 in a 50-nt window (shuffled: 0.016), and viral qCLASH sites are far more
non-canonical still -- measured here at roughly 0.03 true against 0.011 shuffled. Gating
on an absolute rate would reject a correct build.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from genome import Fasta, revcomp          # noqa: E402
from sites import sites, seed7, dna        # noqa: E402
from gates import gene_containment, seed_enrichment  # noqa: E402

ROOT = _HERE.parent.parent
WIN = 50


def read_mature(path: Path, prefixes=("ebv-", "kshv-")) -> pd.DataFrame:
    """miRBase mature entries for the given organisms: name, accession, DNA sequence."""
    # miRBase writes one sequence line per entry; this does not handle wrapped FASTA.
    rows, name, acc = [], None, None
    for line in Path(path).read_text().splitlines():
        if line.startswith(">"):
            p = line[1:].split()
            name, acc = (p[0], p[1]) if len(p) > 1 else (p[0], "")
        elif name is not None and name.startswith(prefixes):
            rows.append({"mirna_name": name, "mirna_id": acc, "mirna_seq": dna(line.strip())})
            name = None
    return pd.DataFrame(rows).drop_duplicates("mirna_id")


def human_seeds(path: Path) -> set[str]:
    """Every 7-mer seed used by a human miRNA (data/mirbase_mature_hg38.tsv)."""
    h = pd.read_csv(path, sep="\t")
    return {seed7(s) for s in h["sequence"].astype(str) if len(str(s)) >= 8}


def training_seeds(path: Path) -> set[str]:
    """7-mer seeds of every miRNA in MRESeeker's training split.

    Read from the tracked snapshot ``src/viral/train_seeds.txt`` (985 seeds over the
    1179 miRNAs of manakov_train_nochr2); see that file's header for provenance and the
    regeneration command. This is the stratification that matters: a viral miRNA whose
    seed is novel to the model cannot be scored well by seed recall alone.

    Using the *training* split rather than manakov_test/leftout as a proxy is not
    cosmetic. The proxy would still have called kshv-miR-K12-11 seed-novel, but only by
    luck -- it is the real training repertoire that settles whether a seed was seen.
    """
    return {l.strip() for l in Path(path).read_text().splitlines()
            if l.strip() and not l.startswith("#")}


def cut(fa: Fasta, chrom: str, lo: int, hi: int, minus: bool, win: int = WIN) -> str:
    """A *win*-nt window centred on the half-open genomic interval [lo, hi)."""
    mid = (lo + hi) // 2
    s = mid - win // 2
    seq = fa.fetch(chrom, s, s + win)
    return revcomp(seq) if minus else seq


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sites", default=f"{ROOT}/data/viral/tarbase_viral_sites.tsv")
    ap.add_argument("--mature", default=f"{ROOT}/data/viral/ref/mature.fa")
    ap.add_argument("--human-seeds", default=f"{ROOT}/data/mirbase_mature_hg38.tsv")
    ap.add_argument("--train-seeds", default=str(_HERE / "train_seeds.txt"),
                    help="7-mer seeds of the model's training repertoire.")
    ap.add_argument("--out", default=f"{ROOT}/data/viral/viral_positives.tsv")
    ap.add_argument("--meta", default=f"{ROOT}/data/viral/viral_meta.tsv")
    ap.add_argument("--genome", default=None)
    ap.add_argument("--one-based", type=int, default=1,
                    help="1 if mre_start is 1-based inclusive (default), 0 if half-open.")
    ap.add_argument("--gate-containment", type=float, default=0.95,
                    help="minimum fraction of MREs inside their own GENCODE gene (0 disables).")
    ap.add_argument("--gate-enrichment", type=float, default=1.5,
                    help="minimum true/shuffled canonical-site ratio (0 disables).")
    ap.add_argument("--max-sites", type=int, default=0,
                    help="Seeded random subsample of the de-duplicated MREs (0 = all). "
                         "The hybrid host control needs this: the same libraries yield "
                         "754k human sites against 29k viral ones, and an arm 26x the "
                         "size of the one it controls costs hours of competitor runtime "
                         "for no extra resolution. Applied after de-duplication, so the "
                         "sample is over distinct MREs, and seeded so it is stable.")
    ap.add_argument("--methods", default="chimeric", choices=["chimeric", "other", "all"])
    ap.add_argument("--pubmed", default="",
                    help="Comma-separated PMIDs to keep. Used by the host control to "
                         "restrict human sites to the two viral qCLASH studies "
                         "(33956915 Ungerleider 2021, 29386283 Gay 2018).")
    ap.add_argument("--mirna-prefixes", default="ebv-,kshv-",
                    help="miRBase organism prefixes to read sequences for.")
    args = ap.parse_args()

    df = pd.read_csv(args.sites, sep="\t", keep_default_na=False, na_values=[""])
    n_all = len(df)
    if args.methods == "chimeric":
        df = df[df.is_chimeric == 1]
    elif args.methods == "other":
        df = df[df.is_chimeric == 0]
    df = df.dropna(subset=["chromosome", "mre_start", "mre_end", "strand"])
    if "species" in df:
        df = df[df.species.eq("Homo sapiens")]   # TarBase also holds mouse (MHV68) targets
    if args.pubmed:
        keep = {x.strip() for x in args.pubmed.split(",") if x.strip()}
        df = df[df.pubmed_id.astype(str).isin(keep)]
    print(f"{n_all} site rows -> {len(df)} after method/coordinate filter "
          f"({args.methods}; methods: {sorted(df.method.unique())})")

    # One row per distinct MRE. The same site recurs across cell lines and publications;
    # keeping those duplicates would weight well-studied sites more heavily.
    key = ["mirna_id", "chromosome", "mre_start", "mre_end", "strand"]
    mre = df.sort_values("year").drop_duplicates(key, keep="first").reset_index(drop=True)
    print(f"{len(mre)} unique MREs, {mre.mirna_id.nunique()} viral miRNAs, "
          f"{mre.gene_name.nunique()} genes")

    if args.max_sites and len(mre) > args.max_sites:
        mre = (mre.sample(args.max_sites, random_state=0)
                  .sort_index().reset_index(drop=True))
        print(f"subsampled to {len(mre)} MREs (--max-sites, seed 0)")

    mat = read_mature(Path(args.mature), tuple(args.mirna_prefixes.split(",")))
    mre = mre.merge(mat, on="mirna_id", how="inner", suffixes=("", "_mb"))
    print(f"{len(mre)} MREs after joining miRBase sequences by MIMAT accession")

    fa = Fasta(args.genome) if args.genome else Fasta()
    hseeds = human_seeds(Path(args.human_seeds))
    mre["seed"] = mre.mirna_seq.map(seed7)
    # Two different questions, kept apart: has any human miRNA this seed at all, and did
    # the model's own training repertoire contain it? The second is the load-bearing one.
    mre["seed_in_mirbase"] = mre.seed.isin(hseeds)
    mre["seed_in_training"] = mre.seed.isin(training_seeds(Path(args.train_seeds)))
    mre["seed_stratum"] = mre.seed_in_training.map({True: "seed_shared", False: "seed_novel"})

    ob = args.one_based
    lo = mre.mre_start.astype(int) - ob
    hi = mre.mre_end.astype(int)
    mre["gene"] = [cut(fa, c, l, h, s == "Minus")
                   for c, l, h, s in zip(mre.chromosome, lo, hi, mre.strand)]

    n0 = len(mre)
    mre = mre[mre.gene.str.len() == WIN]
    mre = mre[~mre.gene.str.contains("[^ACGTU]", regex=True)]
    print(f"\n{n0} -> {len(mre)} MREs with a clean {WIN}-nt window "
          f"(dropped short/contig-edge and non-ACGT)")

    # Dedup on the chimeric key, as src/cnn/predict_cnn.py:chimeric_key does.
    chim = mre.mirna_seq.str.upper() + mre.gene.str.upper()
    mre = mre[~chim.duplicated(keep="first")].reset_index(drop=True)
    print(f"{len(mre)} after de-duplicating identical (miRNA, window) pairs")

    # ---------------------------------------------------------------- gates
    hum = pd.read_csv(args.human_seeds, sep="\t")
    decoys = [str(x).upper().replace("U", "T") for x in hum["sequence"]
              if isinstance(x, str) and len(str(x)) >= 8]
    true_r, shuf_r = seed_enrichment(mre.gene, mre.mirna_seq, decoys)
    ratio = true_r / shuf_r if shuf_r else float("inf")
    print(f"\nGATE seed enrichment: canonical-site rate {true_r:.4f} true vs "
          f"{shuf_r:.4f} shuffled = {ratio:.2f}x")
    print("  (reference, manakov_test positives: 0.367 true vs 0.016 shuffled = 23x."
          " Viral qCLASH sites being overwhelmingly non-canonical is the point of the"
          " seed-free stratum, not a defect.)")

    try:
        ok, tested, bad = gene_containment(mre)
        frac = ok / tested if tested else 0.0
        print(f"GATE gene containment: {ok}/{tested} MREs inside their own GENCODE gene "
              f"= {frac:.4f}")
        for bb in bad:
            print(f"    fail: {bb}")
    except FileNotFoundError as e:
        print(f"GATE gene containment: SKIPPED ({e}); set GENCODE_GTF to enable")
        frac, tested = 1.0, 0

    if args.gate_containment and tested >= 50 and frac < args.gate_containment:
        sys.exit(f"ERROR: only {frac:.3f} of MREs fall inside their own gene, below the "
                 f"{args.gate_containment} floor. The genome build, the chromosome naming "
                 f"or the coordinate base is wrong -- do not treat a low model score on "
                 f"this set as a result.")
    if args.gate_enrichment and ratio < args.gate_enrichment:
        sys.exit(f"ERROR: seed enrichment {ratio:.2f}x is below the "
                 f"{args.gate_enrichment}x floor, so the miRNA-to-site assignment carries "
                 f"no detectable signal. Check the strand convention before going on.")

    # miRNA "family" = the hairpin stem, e.g. kshv-miR-K12-11-3p -> kshv-mir-K12-11.
    fam = (mre.mirna_name.str.replace("-5p$", "", regex=True)
                         .str.replace("-3p$", "", regex=True)
                         .str.replace("miR", "mir", regex=False))
    out = pd.DataFrame({"gene": mre.gene, "noncodingRNA": mre.mirna_seq,
                        "noncodingRNA_fam": fam, "label": 1})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, sep="\t", index=False)

    meta_cols = ["mirna_name", "mirna_id", "seed", "seed_stratum", "seed_in_training",
                 "seed_in_mirbase", "gene_name", "gene_id",
                 "chromosome", "mre_start", "mre_end", "strand", "gene_location",
                 "transcript_id", "method", "cell_line", "pubmed_id", "year", "mre_id",
                 "micro_tscore"]
    mre[meta_cols].to_csv(args.meta, sep="\t", index=False)

    print(f"\nwrote {len(out)} positives -> {args.out}")
    print(f"      row-aligned metadata -> {args.meta}")
    n_sh = mre[mre.seed_in_training].mirna_name.nunique()
    print(f"  miRNAs with a seed the model saw in training: {n_sh} "
          f"({mre.seed_in_training.sum()} MREs); seed-novel: "
          f"{mre.mirna_name.nunique() - n_sh} ({(~mre.seed_in_training).sum()} MREs)")
    print(f"  regions: {mre.gene_location.value_counts().to_dict()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
