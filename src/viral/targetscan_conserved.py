#!/usr/bin/env python3
"""TargetScan Custom (TargetScanS, conserved sites) as a free-response competitor.

What this is, and why it is not `TargetScan7ctx`
-------------------------------------------------------
This arm is the tool that targetscan.org actually serves under the name "TargetScan
Custom": the page headed "TargetScanHuman 5.2 Custom", which takes nucleotides 2-8 of a
novel small RNA and reports *conserved* 8mer and 7mer sites, citing TargetScanS (Lewis et
al. 2005). It computes no context++ score. It is therefore a different predictor from
`TargetScan7ctx` (src/viral/README.md 3j), which is the current TargetScan 7
seed-match + context++ method run on a custom miRNA -- the route TargetScan's own FAQ
directs you to for a novel miRNA. Both are reported, because they answer different
questions:

  * context++  -- "what does TargetScan's current method say about this viral miRNA?"
  * this arm   -- "what would a virologist actually get from the website?"

Conservation is the whole difference, and it is computed from TargetScan's own 84-species
3'UTR alignment with TargetScan's own unmodified Perl: `targetscan_70_BL_bins.pl` assigns
each UTR a conservation bin, `targetscan_70.pl` finds sites and groups them across
orthologous positions, and `targetscan_70_BL_PCT.pl` turns each group into a branch
length (BL) and flags the site conserved against site-type-specific thresholds -- 8mer
>= 0.8, 7mer-m8 >= 1.3, 7mer-1A >= 1.6 (README_BL_PCT_70.txt).

Why a viral miRNA is the adversarial case for it
------------------------------------------------
Site conservation here is a property of the *human* 3'UTR, not of the miRNA: the question
is whether a 7mer match at a human position is also present at the orthologous position
in other vertebrates. That is well defined for any 7mer, which is exactly why the Custom
page can offer "novel small RNAs" at all. But a BART or K12 seed is arbitrary with
respect to human 3'UTR evolution -- no vertebrate lineage has been under selection to
retain sites for a herpesvirus miRNA -- so a genuine viral target site has no reason to
be conserved, and the filter should remove most true positives for reasons that have
nothing to do with targeting. The recall this arm measures is therefore a property of the
*tool's premise*, and it is reported as such rather than as a statement about seed
matching: the unfiltered 7mer+ ceiling is already measured by the context++ arm.

PCT is "NA" throughout, as in 3j: PCT is only defined for a highly conserved miRNA family
and there is no such thing for a virally encoded miRNA. It is not used here -- the
conserved flag comes from BL -- so nothing depends on it.

Score, and why conserved sites are ranked by BL
-----------------------------------------------
The web tool emits a *set*, not a ranking, which would give a single operating point. BL
is continuous and is the quantity its own threshold is applied to, so this arm keeps only
the sites the tool would show (conserved flag "x") and ranks those by BL. The loosest
threshold therefore reproduces the tool's own output exactly -- every site it would list,
and no other -- and the curve above it says how the conserved sites order among
themselves. A window with no conserved site gets a finite sentinel far below every real
score, not NaN, for the reason given in 3j: NaN is `valid.npy`'s meaning.

Coordinates are anchored by sequence, not by annotation
-------------------------------------------------------
TargetScan's alignment is keyed by its own RefSeq-based UTR set, whose human 3'UTR for a
gene is generally not the GENCODE 3'UTR this scan is built from. Rather than assume the
two agree, `project` takes each conserved site with flanking sequence from TargetScan's
own human UTR and locates that string in this arm's transcript 3'UTR, requiring a unique
match. A site whose anchor is absent or repeated is dropped and counted, so an annotation
difference costs recall visibly instead of silently misplacing a site.

Window attribution matches `targetscan_context.py` (the 50-nt window must contain the
7-8 nt seed site, consistent with `froc_scan.index_arm`'s `min(20, b - a)` overlap rule).

Stages
------
    targetscan_conserved.py prepare --arm utr3   # filter the 84-species alignment, write inputs
    targetscan_conserved.py run     --arm utr3   # BL_bins -> targetscan_70 -> BL_PCT
    targetscan_conserved.py project --arm utr3   # conserved human sites -> score vector

`froc_scan.py score` then picks the result up with no change, because it discovers
predictors by globbing `scores_*.npy`.
"""
from __future__ import annotations

import argparse
import collections
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import cachekey                                            # noqa: E402
import froc_scan as F                                      # noqa: E402
from genome import Fasta                                   # noqa: E402
from targetscan_context import (NO_SITE, keyed_candidates,   # noqa: E402
                               utr3_sequence, utr_map)
from transcripts import Transcripts                        # noqa: E402

NAME = "TargetScanS_Custom"
HUMAN = "9606"

# TargetScan's own download, unpacked by `fetch_data.sh`: the 84-species 3'UTR alignment
# and the branch-length/PCT scripts with their phylogenies.
CONS_DIR = F.ROOT / "data" / "viral" / "targetscan_cons"
ALIGN = CONS_DIR / "dl" / "UTR_Sequences.txt"
BLPCT = CONS_DIR / "blpct"
TS70 = F.ROOT / "data" / "viral" / "targetscan7" / "targetscan_70.pl"

# Site classes targetscan_70.pl emits, in its own vocabulary, with the BL threshold each
# is held to by targetscan_70_BL_PCT.pl. targetscan_70.pl also reports 6mers, which the
# Custom page does not show and which have no BL threshold, so they are filtered out.
SITE_TYPES = {"8mer-1a": 0.8, "7mer-m8": 1.3, "7mer-1a": 1.6}

# Positive control: let-7's seed (nt 2-8 of the mature RNA), the most deeply conserved
# miRNA family in vertebrates. See `cmd_prepare`.
CONTROL_FAM = "let-7-control"
CONTROL_SEED = "GAGGUAG"

# Flank taken either side of a site when anchoring it by sequence. Long enough that the
# anchor is essentially always unique in a single 3'UTR (8 + 2*12 = 32 nt), short enough
# to survive small annotation differences near the site.
FLANK = 12


def work_dir(arm: str) -> Path:
    return F.OUTD / F.tag(arm) / "targetscan_cons"


def degap(seq: str) -> str:
    """TargetScan's aligned UTR -> plain DNA: gaps out, U->T, ORF-overlap case folded."""
    return seq.replace("-", "").upper().replace("U", "T")


# --------------------------------------------------------------------- inputs
def cmd_prepare(arm: str) -> None:
    """Filter the 84-species alignment to this arm's genes and write TargetScan's inputs."""
    if not ALIGN.exists():
        sys.exit(f"{ALIGN} is missing -- run `bash src/viral/fetch_data.sh` first")
    w = work_dir(arm)
    w.mkdir(parents=True, exist_ok=True)
    space, mirnas, _step, _bp = F.load_space(arm)
    seqs = {m: s for m, s in F.mirna_table().itertuples(index=False)}

    # TargetScan's alignment is keyed by gene symbol; the scan space is keyed by ENSG.
    meta = pd.read_csv(F.min2_meta(), sep="\t")
    sym2gene: dict[str, str] = {}
    for sym, gid in meta[["gene_name", "gene_id"]].drop_duplicates().itertuples(index=False):
        if str(gid) in space:
            sym2gene.setdefault(str(sym), str(gid))
    if not sym2gene:
        sys.exit(f"arm {arm}: no gene symbol in the scan space -- was `froc_scan.py build` run?")

    # One streaming pass over 7.3 GB: keep the rows of genes we scan, and remember which
    # RefSeq UTR belongs to which gene. Species IDs come from the file itself.
    species: set[str] = set()
    idmap: dict[str, str] = {}
    kept = rows = 0
    with ALIGN.open() as fh, (w / "UTR_sequences_all.txt").open("w") as out:
        next(fh)
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) < 5:
                continue
            refseq, sym, sp, seq = f[0], f[2], f[3], f[4]
            g = sym2gene.get(sym)
            if g is None:
                continue
            rows += 1
            species.add(sp)
            if sp == HUMAN:
                idmap[refseq] = g
                kept += 1
            out.write(f"{refseq}\t{sp}\t{seq}\n")
    if not idmap:
        sys.exit(f"arm {arm}: the alignment has no human row for any gene in the scan space")

    # Each viral miRNA is its own family, keyed by its 7mer seed (nt 2-8). Every species
    # is listed: targetscan_70.pl looks for sites only in species where the family is
    # annotated, and conservation cannot be assessed unless the seed is sought in all of
    # them -- which is what the Custom page does for a novel small RNA.
    allsp = ";".join(sorted(species, key=int))
    with (w / "miR_Family_info.txt").open("w") as fh:
        for m in mirnas:
            s = seqs[m].upper().replace("T", "U")
            fh.write(f"{m}\t{s[1:8]}\t{allsp}\n")
        # Positive control, and the reason `run` can tell a real zero from a broken one.
        # A viral seed having no conserved site is the expected result here, so it must
        # not be asserted away -- but it is indistinguishable from a silent failure of
        # the species list or the phylogeny files, both of which would also yield zero.
        # let-7 is the most deeply conserved family there is, scored over the same genes,
        # the same alignment and the same thresholds, so if it finds conserved sites the
        # pipeline works and a viral zero is biology. It is not in the scan space, so
        # `project` drops it as "miRNA not in scan space" and it cannot reach the grid.
        fh.write(f"{CONTROL_FAM}\t{CONTROL_SEED}\t{allsp}\n")

    # Both BL scripts read their phylogenies and background frequencies from a directory
    # called PCT_parameters in the working directory; the name is hard-coded.
    pct = w / "PCT_parameters"
    pct.mkdir(exist_ok=True)
    for pat in ("Tree.generic.txt", "Tree.bin_*.txt", "*_PCT_parameters.txt"):
        for src in BLPCT.glob(pat):
            shutil.copy2(src, pct / src.name)

    pd.DataFrame(sorted(idmap.items()), columns=["refseq", "gene_id"]).to_csv(
        w / "utr_index.tsv", sep="\t", index=False)
    print(f"arm {arm}: {kept:,} human UTRs over {len(sym2gene):,} of {len(space):,} genes, "
          f"{rows:,} alignment rows, {len(species)} species, {len(mirnas)} miRNAs")
    miss = len(space) - len(sym2gene)
    if miss:
        print(f"  {miss:,} of the arm's genes have no symbol in TargetScan's UTR set")
    print(f"  -> {w}")


# ------------------------------------------------------------------------ run
def _pixi(args: list[str], cwd: Path, stdout: Path | None = None) -> None:
    man = F.ROOT / "dependencies" / "targetscan" / "pixi.toml"
    cmd = ["pixi", "run", "--frozen", "--manifest-path", str(man), *args]
    if stdout is None:
        subprocess.run(cmd, cwd=cwd, check=True)
        return
    with stdout.open("w") as fh:
        subprocess.run(cmd, cwd=cwd, check=True, stdout=fh)


def cmd_run(arm: str) -> None:
    """Run TargetScan's three unmodified scripts: BL_bins, targetscan_70, BL_PCT."""
    w = work_dir(arm)
    if not (w / "UTR_sequences_all.txt").exists():
        sys.exit(f"arm {arm}: run `prepare` first")
    for name in ("targetscan_70_BL_bins.pl", "targetscan_70_BL_PCT.pl"):
        shutil.copy2(BLPCT / name, w / name)
    shutil.copy2(TS70, w / "targetscan_70.pl")

    _pixi(["perl", "targetscan_70_BL_bins.pl", "UTR_sequences_all.txt"], w,
          stdout=w / "UTRs_median_BLs_bins.txt")
    _pixi(["perl", "targetscan_70.pl", "miR_Family_info.txt",
           "UTR_sequences_all.txt", "ts70.out"], w)
    _pixi(["perl", "targetscan_70_BL_PCT.pl", "miR_Family_info.txt", "ts70.out",
           "UTRs_median_BLs_bins.txt"], w, stdout=w / "ts70.BL_PCT.txt")

    df = _read_blpct(w)
    human = df[df.species_ID.astype(str) == HUMAN]
    if human.empty:
        sys.exit(f"arm {arm}: BL_PCT returned no human row at all -- check the species "
                 f"list in miR_Family_info.txt against the alignment")
    ctrl = human[human.mirna == CONTROL_FAM]
    viral = human[human.mirna != CONTROL_FAM]
    seen = viral[viral.site_type.isin(SITE_TYPES)]
    cons = seen[seen.conserved == "x"]
    ctrl_cons = ctrl[(ctrl.conserved == "x") & ctrl.site_type.isin(SITE_TYPES)]

    # The control has to come back conserved somewhere; a viral zero need not, and is the
    # expected result. Asserting the control is what makes that zero readable.
    if ctrl_cons.empty:
        sys.exit(f"arm {arm}: the let-7 control found {len(ctrl):,} human sites but none "
                 f"conserved. let-7 is the most deeply conserved family there is, so this "
                 f"is a broken pipeline (species list, or the PCT_parameters trees), not "
                 f"biology. A viral zero cannot be read until this passes.")

    print(f"arm {arm}: {len(df):,} site rows, {len(human):,} human")
    print(f"  let-7 control: {len(ctrl_cons):,} conserved 7mer+ sites of "
          f"{len(ctrl[ctrl.site_type.isin(SITE_TYPES)]):,} -- pipeline OK")
    pct = f"{len(cons) / len(seen):.2%}" if len(seen) else "n/a"
    print(f"  viral miRNAs: {len(cons):,} conserved 7mer+ sites of {len(seen):,} ({pct})")
    if cons.empty:
        print("  no conserved viral site: the arm will score every window as no-call, "
              "which is the finding, not a failure")
    print(f"  -> {w / 'ts70.BL_PCT.txt'}")


def _read_blpct(w: Path) -> pd.DataFrame:
    """BL_PCT's 14 named columns, renamed to what this module uses."""
    df = pd.read_csv(w / "ts70.BL_PCT.txt", sep="\t", dtype=str).fillna("")
    want = {"Gene_ID": "refseq", "miRNA_family_ID": "mirna", "species_ID": "species_ID",
            "UTR_start": "utr_start", "UTR_end": "utr_end", "Site_type": "site_type",
            "Branch length score": "branch_length", "Conserved": "conserved"}
    missing = [c for c in want if c not in df.columns]
    if missing:
        sys.exit(f"ts70.BL_PCT.txt is missing columns {missing}; got {list(df.columns)}")
    return df.rename(columns=want)


# -------------------------------------------------------------------- project
def cmd_project(arm: str) -> None:
    """Map conserved human sites onto the scan grid and write `scores_<NAME>.npy`."""
    w = work_dir(arm)
    if not (w / "ts70.BL_PCT.txt").exists():
        sys.exit(f"arm {arm}: run `run` first")
    key = F.require_space(arm)
    space, mirnas, step, _bp = F.load_space(arm)
    midx = {m: i for i, m in enumerate(mirnas)}
    genes, gi, ivi, mi, lo, n, off = F.groups_of(space, len(mirnas), step)
    gidx = {g: a for a, g in enumerate(genes)}
    blk = {(int(a), int(b), int(c)): k for k, (a, b, c) in enumerate(zip(gi, ivi, mi))}

    df = _read_blpct(w)
    df = df[(df.species_ID.astype(str) == HUMAN) & (df.conserved == "x")]
    df = df[df.site_type.isin(SITE_TYPES) & (df.mirna != CONTROL_FAM)]
    # Not an error: a viral miRNA having no conserved site is this arm's expected result,
    # and the score vector is then all-sentinel -- recall 0 at every budget, which is a
    # measurement. `run` has already asserted the let-7 control, so the pipeline is known
    # to work and this zero can be read as biology.
    if df.empty:
        print(f"arm {arm}: no conserved viral site of classes {tuple(SITE_TYPES)} -- "
              f"writing an all-no-call score vector")

    idx = pd.read_csv(w / "utr_index.tsv", sep="\t")
    rs2gene = dict(zip(idx.refseq.astype(str), idx.gene_id.astype(str)))

    # TargetScan's own human UTR per RefSeq, ungapped: the frame its site coordinates
    # count in, and the source of each site's anchor sequence.
    ts_utr: dict[str, str] = {}
    with (w / "UTR_sequences_all.txt").open() as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) == 3 and f[1] == HUMAN:
                ts_utr[f[0]] = degap(f[2])

    # This arm's own 3'UTRs, per gene, with each base's genomic coordinate.
    T = Transcripts()
    cand = keyed_candidates(arm, T)
    fa = Fasta()
    ours: dict[str, list[tuple[str, np.ndarray]]] = {}
    for g in space:
        for tid, tx in cand.get(g, ()):
            u, spans = utr3_sequence(tx, fa)
            if len(u) < F.WIN or not spans:
                continue
            m = utr_map(sorted(spans, reverse=tx.strand == "-"), tx.strand)
            ours.setdefault(g, []).append((u, m))
    fa.close()

    s = np.full(int(off[-1]), NO_SITE, dtype=np.float32)
    ivs_of = {g: space[g][2] for g in genes}
    placed = skipped = 0
    reasons: collections.Counter = collections.Counter()
    for r in df.itertuples(index=False):
        g = rs2gene.get(str(r.refseq))
        mir = str(r.mirna)
        if g is None or g not in gidx:
            skipped += 1
            reasons.update(["unknown UTR id"])
            continue
        if mir not in midx:
            skipped += 1
            reasons.update(["miRNA not in scan space"])
            continue
        tsu = ts_utr.get(str(r.refseq), "")
        a1, b1 = int(r.utr_start), int(r.utr_end)
        if not (1 <= a1 <= b1 <= len(tsu)):
            skipped += 1
            reasons.update(["site outside TargetScan's UTR"])
            continue
        anchor = tsu[max(0, a1 - 1 - FLANK):b1 + FLANK]
        try:
            bl = float(r.branch_length)
        except (TypeError, ValueError):
            skipped += 1
            reasons.update(["no branch length"])
            continue

        # Anchor the site in this arm's own 3'UTR by sequence, requiring a unique match.
        found = None
        for u, m in ours.get(g, ()):
            i = u.find(anchor)
            if i < 0:
                continue
            if u.find(anchor, i + 1) >= 0:
                found = "repeated"
                break
            off_in = i + (a1 - 1 - max(0, a1 - 1 - FLANK))
            found = (m[off_in:off_in + (b1 - a1 + 1)],)
            break
        if found is None:
            skipped += 1
            reasons.update(["anchor not in this arm's UTR"])
            continue
        if found == "repeated":
            skipped += 1
            reasons.update(["anchor repeated in the UTR"])
            continue
        gp = found[0]
        if gp.size == 0:
            skipped += 1
            reasons.update(["empty genomic span"])
            continue
        a, b = int(gp.min()), int(gp.max()) + 1
        c_lo, c_hi = b - F.WIN // 2, a + F.WIN // 2
        val = np.float32(bl)
        mi_ = midx[mir]
        hit = False
        for j, (ls, le) in enumerate(ivs_of[g]):
            k = blk.get((gidx[g], j, mi_))
            if k is None:
                continue
            cs_ = np.arange(ls, le, step)
            sel = np.where((cs_ > c_lo) & (cs_ < c_hi))[0]
            if len(sel):
                np.maximum.at(s, off[k] + sel, val)
                hit = True
        if hit:
            placed += 1
        else:
            skipped += 1
            reasons.update(["no window contains the site"])

    print(f"arm {arm}: placed {placed:,} of {placed + skipped:,} conserved human sites")
    for why, k in reasons.most_common():
        print(f"    skipped, {why}: {k:,}")
    called = int((s > NO_SITE).sum())
    print(f"  rows with a call: {called:,} / {len(s):,} ({called / len(s):.3%})")

    out = F.OUTD / F.tag(arm) / f"scores_{NAME}.npy"
    cachekey.drop(out)
    np.save(out, s)
    cachekey.write(out, key)
    print(f"  -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["prepare", "run", "project"])
    ap.add_argument("--arm", default="utr3", choices=["utr3", "all"])
    ap.add_argument("--dataset", default=F.DEFAULT_DATASET)
    a = ap.parse_args()
    F.DATASET = a.dataset
    {"prepare": cmd_prepare, "run": cmd_run, "project": cmd_project}[a.cmd](a.arm)


if __name__ == "__main__":
    main()
