#!/usr/bin/env python3
"""Negatives for the viral benchmark: two designs, because they ask different questions.

microT-CNN's viral evaluation has no negatives at all -- it reports recall on positives,
where a model that scores everything highly looks perfect. Both sets below fix that.

**twin** (primary).  Keep the positive's 50-nt window and re-pair it with a *different*
viral miRNA that is never observed binding that gene. Positive and negative share the
window, so every property of the site alone -- accessibility, conservation, region,
mappability -- is constant within the pair and only miRNA-specific signal can separate
them. That is what makes ``twin_auc`` meaningful, and it is the same twin construction
used by the 3'UTR-context work.

**siteswap** (secondary).  Keep the viral miRNA and draw a decoy window from the human
AGO2-bound site pool (``data/mirbench_orig/manakov_{test,leftout}.tsv``). This mirrors how
the eight README benchmark sets were built, so the APS/AUROC numbers sit on the same axis
as that panel -- but only once read against the provenance control below.

**provenance** (control for *siteswap*).  The siteswap comparison has a confound: viral
positives are windows cut from TarBase coordinates, while decoys come from the Manakov
pool and were anchored by HybriDetector on a read. A model could separate them on window
style alone. This third set re-runs siteswap with the miRNA side randomised on *both*
classes, so the only thing left to separate is provenance. Whatever AUROC a predictor
scores here is the floor that its siteswap number has to beat before it means anything.
The twin set is immune to this by construction, which is why it is the primary one.

All three samplers are deterministic: the per-miRNA RNG is seeded from
``sha256(miRNA name)``, as in the miRBench negative sampler.

    python3 src/viral/make_negatives.py
"""
from __future__ import annotations

import argparse
import hashlib
import random
import sys
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent.parent
sys.path.insert(0, str(_HERE))

import cachekey                               # noqa: E402


def _rng(name: str) -> random.Random:
    """Deterministic per-miRNA RNG, keyed the way make_matched_negatives.py keys its seeds."""
    h = hashlib.sha256(name.encode()).hexdigest()
    return random.Random(int(h, 16) % (2 ** 32 - 1))


def twin_negatives(pos: pd.DataFrame, meta: pd.DataFrame, seed: int = 0
                   ) -> tuple[pd.DataFrame, pd.DataFrame, list[int]]:
    """Re-pair each window with a viral miRNA never seen binding that gene.

    The decoy miRNAs are drawn **frequency-matched**: the multiset of miRNAs in the
    negative class is the same as in the positive class, only permuted across windows.
    Sampling uniformly from the eligible miRNAs instead would leave a miRNA that supplies
    30% of the positives with a ~1/69 share of the negatives, and a model could then win
    by learning which miRNAs are common rather than anything about binding. Matching the
    shares is what the miRBench negative sampler does, for the same reason.

    Returns ``(positives, negatives, kept_rows)``, where *kept_rows* indexes the
    metadata. A window with no eligible decoy drops **both**
    members of its pair: the set is written as ``[positives; negatives]`` and read back
    positionally by ``twin_auc``, so dropping only the negative and compacting would
    re-pair every positive after it with someone else's twin -- a silent corruption that
    shows up as a plausible-looking number, not an error.
    """
    bound: dict[str, set[str]] = {}
    for g, m in zip(meta.gene_name, meta.mirna_name):
        bound.setdefault(str(g), set()).add(str(m))
    seq = dict(zip(meta.mirna_name, pos.noncodingRNA))
    fam = dict(zip(meta.mirna_name, pos.noncodingRNA_fam))

    slots = list(zip(pos.gene, meta.gene_name.astype(str), meta.mirna_name.astype(str)))
    supply = [m for _, _, m in slots]                   # exactly the positive multiset
    rng = random.Random(seed)
    rng.shuffle(supply)

    # Hardest slots first: a window in a gene bound by many miRNAs has the fewest
    # eligible decoys, so serving it last is how a greedy assignment strands itself.
    order = sorted(range(len(slots)), key=lambda i: -len(bound.get(slots[i][1], ())))

    rows = [None] * len(slots)
    for i in order:
        w, gene, mine = slots[i]
        forbidden = bound.get(gene, set()) | {mine}
        pick = next((j for j, m in enumerate(supply) if m not in forbidden), None)
        if pick is None:
            continue
        m = supply.pop(pick)
        rows[i] = {"gene": w, "noncodingRNA": seq[m], "noncodingRNA_fam": fam[m], "label": 0}

    keep = [i for i, r in enumerate(rows) if r is not None]
    if len(keep) < len(rows):
        print(f"  twin: {len(rows) - len(keep)} windows had no eligible decoy miRNA; "
              f"both members of those pairs dropped")
    kept_pos = pos.iloc[keep].reset_index(drop=True)
    out = pd.DataFrame([rows[i] for i in keep])

    name_of = {v: k for k, v in seq.items()}
    want = kept_pos.noncodingRNA.map(name_of).value_counts(normalize=True)
    got = out.noncodingRNA.map(name_of).value_counts(normalize=True)
    drift = float((want - got).abs().reindex(want.index).fillna(want).max())
    print(f"  twin: miRNA share drift between classes = {drift:.4f} (0 is perfect)")
    return kept_pos, out, keep


def siteswap_negatives(pos: pd.DataFrame, meta: pd.DataFrame, pool_paths: list[Path],
                       ) -> pd.DataFrame:
    """Keep the viral miRNA, swap in a human AGO2-bound window from the Manakov pool.

    The only exclusion is that a decoy is never one of the viral positive windows. Gene-
    level exclusion is not possible here -- the pool TSVs carry the window sequence but no
    gene identity -- and it is not needed: the Manakov libraries come from cells that
    contain no viral miRNA, so a decoy window being a genuine EBV/KSHV target site is a
    negligible risk, and any such case would only make this set harder, not easier.
    """
    frames = []
    for p in pool_paths:
        d = pd.read_csv(p, sep="\t", usecols=["gene", "label"])
        frames.append(d[d.label == 1][["gene"]])
    pool = pd.concat(frames).gene.astype(str)
    pool = pool[(pool.str.len() == 50) & ~pool.str.contains("[^ACGTU]", regex=True)]
    pool = pool.drop_duplicates().tolist()
    print(f"  siteswap: decoy pool = {len(pool)} distinct human AGO2-bound 50-nt windows")

    own = set(pos.gene.astype(str))                     # never hand back a viral positive window
    rows = []
    for i, (seq, fam, mine) in enumerate(zip(pos.noncodingRNA, pos.noncodingRNA_fam,
                                             meta.mirna_name)):
        rng = _rng(f"{mine}|swap|{i}")
        for _ in range(20):
            w = rng.choice(pool)
            if w not in own:
                rows.append({"gene": w, "noncodingRNA": seq,
                             "noncodingRNA_fam": fam, "label": 0})
                break
    return pd.DataFrame(rows)


def provenance_control(pos: pd.DataFrame, neg: pd.DataFrame) -> pd.DataFrame:
    """siteswap with the miRNA randomised on both sides: separates style, not binding."""
    pool = sorted(set(pos.noncodingRNA))
    fam = dict(zip(pos.noncodingRNA, pos.noncodingRNA_fam))
    rows = []
    for lab, df in ((1, pos), (0, neg)):
        for i, w in enumerate(df.gene):
            m = _rng(f"prov|{lab}|{i}").choice(pool)
            rows.append({"gene": w, "noncodingRNA": m,
                         "noncodingRNA_fam": fam[m], "label": lab})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--positives", default=f"{ROOT}/data/viral/viral_positives.tsv")
    ap.add_argument("--meta", default=f"{ROOT}/data/viral/viral_meta.tsv")
    ap.add_argument("--pool", nargs="*",
                    default=[f"{ROOT}/data/mirbench_orig/manakov_test.tsv",
                             f"{ROOT}/data/mirbench_orig/manakov_leftout.tsv"])
    ap.add_argument("--out-dir", default=f"{ROOT}/data/viral")
    ap.add_argument("--prefix", default="viral",
                    help="Output file prefix: <prefix>_twin.tsv etc. The host control "
                         "uses 'host' so both arms live side by side.")
    ap.add_argument("--only", nargs="*", default=None,
                    help="Build only these sets (default all three). The host control "
                         "needs just 'twin': siteswap and provenance ask about window "
                         "provenance, which is the same question for both arms.")
    args = ap.parse_args()

    pos = pd.read_csv(args.positives, sep="\t")
    meta = pd.read_csv(args.meta, sep="\t")
    if len(pos) != len(meta):
        sys.exit(f"ERROR: {len(pos)} positives but {len(meta)} metadata rows -- the sidecar "
                 f"must stay row-aligned. Re-run build_windows.py.")
    print(f"{len(pos)} positives")

    out = Path(args.out_dir)
    swap_neg = siteswap_negatives(pos, meta, [Path(p) for p in args.pool])
    twin_pos, twin_neg, twin_keep = twin_negatives(pos, meta)
    allrows = list(range(len(pos)))
    # (set, metadata rows of that set's positives, in order)
    sets = {
        "twin": (pd.concat([twin_pos, twin_neg], ignore_index=True), twin_keep),
        "siteswap": (pd.concat([pos, swap_neg], ignore_index=True), allrows),
        "provenance": (provenance_control(pos, swap_neg), allrows),
    }
    # Row-aligned stratum sidecar, one per set. The eval cannot index viral_meta.tsv
    # positionally: the twin set may drop pairs, so its positives are a subset of the
    # metadata's rows, in order but not one-to-one. Carrying the strata per set keeps the
    # four-column eval TSV clean for the miRBench predictors while staying exact.
    strat_cols = ["seed_stratum", "gene_location", "mirna_name"]
    if args.only:
        sets = {k: v for k, v in sets.items() if k in set(args.only)}
    for name, (df, pos_idx) in sets.items():
        path = out / f"{args.prefix}_{name}.tsv"
        df.to_csv(path, sep="\t", index=False)
        npos = int((df.label == 1).sum())
        if len(pos_idx) != npos:
            sys.exit(f"ERROR: {name} has {npos} positives but {len(pos_idx)} index rows")
        # Indices, not a window -> row lookup: two viral miRNAs can share a window, and a
        # dict keyed on the sequence would hand both of them the same metadata row.
        st = meta.iloc[pos_idx][strat_cols].reset_index(drop=True)
        st = pd.concat([st, st], ignore_index=True).iloc[:len(df)]
        sp = out / f"{args.prefix}_{name}_strata.tsv"
        st.to_csv(sp, sep="\t", index=False)
        # Fingerprint of the set this sidecar was cut from, so eval_viral.strata() can
        # tell "same number of rows" from "same rows". The sidecar carries no window or
        # coordinate column, so without this its alignment is unfalsifiable.
        cachekey.write(sp, cachekey.rows_key(df))
        print(f"  {name:11}: {npos} pos + {int((df.label == 0).sum())} neg -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
