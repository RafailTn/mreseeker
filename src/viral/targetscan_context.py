#!/usr/bin/env python3
"""TargetScan 7 context++ on a custom miRNA, as a free-response competitor.

    python3 src/viral/targetscan_context.py prepare --arm utr3
    python3 src/viral/targetscan_context.py run     --arm utr3
    python3 src/viral/targetscan_context.py project --arm utr3

Then the existing machinery picks it up unchanged, because `froc_scan.py score`
discovers predictors by globbing `scores_*.npy`:

    python3 src/viral/froc_scan.py score --arm utr3
    python3 src/viral/froc_yield.py --dataset kshv_hyb_min2 --arm utr3

What this is, and why it is not `TargetScanCnn_McGeary2019`
----------------------------------------------------------
The panel already carries `TargetScanCnn_McGeary2019`: the 2019 biochemical CNN, run
through miRBench on 50-nt windows. This is the *other* TargetScan — the classic
TargetScan 7 seed-match + context++ pipeline (Agarwal et al. 2015), run from TargetScan's
own distributed Perl on a miRNA it has never annotated. The two are different models and
are reported as two predictors; `TargetScan7ctx` is this one.

This predictor is **not** the web page targetscan.org labels "TargetScan Custom"; that
tool is `TargetScanS_Custom`, a separate arm (see `targetscan_conserved.py`). It is a
different and much older thing: it is headed "TargetScanHuman 5.2 Custom", it runs
TargetScanS (Lewis et al. 2005), it takes only nucleotides 2-8 of the small RNA, and it
reports *conserved* sites only, with no context++ score at all. Scoring a novel miRNA with
context++ is instead what TargetScan's own FAQ directs you to do by hand: "If you'd like
to see all sites for a novel miRNA not included in our database, you can download the
TargetScan code ... and run the TargetScan algorithm on any set of seed regions you want",
and the same download pages ship the context-score scripts. That is exactly the route
taken here. So this is the current TargetScan method applied to a viral miRNA, not a
reproduction of a web tool's output.

Why only the free-response arm
------------------------------
It is not in the twin panel, and the reason is arithmetic rather than taste. TargetScan
emits a row only where there is a 7mer-A1, 7mer-m8 or 8mer. Measured on the shipped twin
sets with `sites.py`, the pairs where *both* arms carry such a site are 5 of 10 877
(`kshv_hyb_min2`) and 17 of 37 571 (`ebv_snu719_min2`) — 0.05% either way. Every other
pair is decided by seed presence alone, and with "no site" scored as worst the twin AUC is
pinned to `0.5 + (pos_only - neg_only)/2` = 0.565 and 0.564, against the Seed6mer
baseline's 0.576. A twin number for this predictor would restate seed presence, not
measure context++, so none is produced. Restricting to seed-bearing positives does not
rescue it: that hands TargetScan a near-1.0 for free, since the twin is unscoreable in
~96% of those pairs. Both directions are degenerate; the free-response arm is not.

Here the same limitation is informative instead of degenerate. TargetScan cannot call a
window it emits no row for, so its recall is capped at the fraction of observed sites that
carry a canonical seed — 13.5% of `kshv_hyb_min2` positives overall and 17.3% in the 3'UTR
stratum — at *every* threshold. That is a ceiling no operating point can buy past, it is
reported as such, and it is the sort of statement the twin design cannot make.

How the score is produced
-------------------------
Context++ scores whole 3'UTRs, not 50-nt windows, so this predictor cannot be a
`predict_chunk` case: a chunk has no UTR around it. Instead TargetScan is run in its own
format — per transcript, over the full spliced 3'UTR — and its calls are then projected
onto this arm's scan grid:

1. `prepare` writes TargetScan's five input files for the genes in the arm's scan space.
2. `run` executes TargetScan's own Perl, unmodified, in `dependencies/targetscan`.
3. `project` maps each scored site from UTR coordinates back to the genome and assigns
   every scan row the best score among the sites its window covers.

Row *r* of the score vector is the window the scan space puts there, so the vector is
read against this arm's positives and validity mask exactly as any other predictor's is.

Decisions the numbers depend on
-------------------------------
**Per transcript, then max to the gene.** The scan space is a per-gene genomic *union* of
3'UTR intervals (`froc_scan.scan_space`), which is not any one transcript and so has no
UTR length, no distance-to-end and no matching ORF — three things context++ reads. So
TargetScan is run on each real transcript that contributed intervals, giving it genuine
transcript features, and a genomic position's score is the maximum over the transcripts
covering it. Max, because the arm already scores a positive as found if *any* window
passes: taking the best available call is the same rule applied to the predictor.

**PCT is `NA`, which the script reads as a zero contribution.** Context++ as of TargetScan
8 carries a PCT (probability of conserved targeting) term, and the upstream
`targetscan_70_BL_PCT.pl` that supplies it needs multi-species UTR alignments and branch
lengths. For a virally encoded miRNA there is nothing to conserve — no other species
carries ebv-miR-BART7 — so PCT is not merely unavailable but undefined, and 0 is its
correct value. The BL_PCT file is therefore synthesised from the site-finder output with
`Pct = NA`, which `targetscan_70_context_scores.pl` turns into
`$PCT_contribution = 0` at its line 328. Verified on TargetScan's own sample data: the PCT
contribution column is 0 on every row, and no other column changes except the totals it
feeds. Cost of the stub on conserved *human* families, where PCT is real, is at most
0.007 of context++ on that sample; on viral miRNAs it is exactly 0.

**AIR = 1, so weighted context++ equals context++.** Affected isoform ratios describe how
many isoforms of a gene carry a site. The scan space is a per-gene union — one effective
isoform — so the ratio is 1 by construction, and the script already defaults a UTR absent
from its AIRs table to 1 with a warning. `weighted context++ score` and `context++ score`
are then identical; the unweighted column is the one read, and the equality is asserted in
`project`.

**Each viral miRNA is its own family.** TargetScan groups miRNAs into seed families and
scores a family once. The viral miRNAs here have distinct 7mer seeds — see the
`seed_novel` share in `results/viral/README.md` — so family and miRNA coincide; the files
are written that way and `project` asserts the mapping stayed one-to-one.

**Score orientation and the no-site sentinel.** Context++ is a repression score: more
negative means more repression. `froc_scan.evaluate` passes a window when `score >= thr`,
so the stored score is `-context++`, higher being more site-like. A window TargetScan
emits no site for gets `NO_SITE`, a finite constant far below every real score — *not*
NaN. NaN is `valid.npy`'s meaning ("this window could not be scored at all": off-contig
or non-ACGT), and reusing it here would quietly drop 86% of the scan from the denominator
and flatter the false-call count. These windows are valid windows that TargetScan declines
to call, which is exactly the fact being measured. `froc_scan.sweep` handles the resulting
spike correctly on its own: the sentinel is a single value after `np.unique`, and
`qs = qs[qs > fin.min()]` drops it as the all-pass threshold.

**Window attribution matches `froc_scan.index_arm`, including its asymmetry.** A site
spanning `[a, b)` is attributed to window centres `b - 25 < p < a + 25`, which is the rule
`index_arm` applies to positives — the window must *contain* the site. Note this is not
the overlap rule that function's own comment derives (`a - 25 < p < b + 25`), and it is
~2.5 windows per positive rather than the "~8" `froc_scan`'s module docstring states. The
convention is matched here rather than corrected, so that predicted calls and observed
hits are commensurable; see `results/viral/README.md` for the discrepancy itself, which
is pre-existing, applies to every predictor in the arm equally, and is not changed by
this file.
"""
from __future__ import annotations

import argparse
import collections
import os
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
from genome import Fasta, revcomp                          # noqa: E402
from transcripts import Transcripts                        # noqa: E402

NAME = "TargetScan7ctx"
SPECIES = "9606"
# Far below any real -context++ (context++ spans roughly [-1.5, 0.3], so the stored score
# spans roughly [-0.3, 1.5]). Finite on purpose: see the module docstring.
NO_SITE = np.float32(-1.0e4)
# TargetScan's own release files, fetched by fetch_data.sh into this directory.
TS_DIR = F.ROOT / "data" / "viral" / "targetscan7"
# The three site classes targetscan_70.pl emits that context++ scores. It also emits
# "6mer", which TargetScan does not treat as a predicted site; it is kept out of the
# score so the predictor is the one targetscan.org serves.
SCORED_SITES = ("8mer-1a", "7mer-m8", "7mer-1a")


def work_dir(arm: str) -> Path:
    return F.OUTD / F.tag(arm) / "targetscan7"


def keyed_candidates(arm: str, T: Transcripts) -> dict[str, list[tuple[str, object]]]:
    """Per gene, its contributing transcripts as ``(unversioned ENST, Transcript)``.

    ``froc_scan.tx_candidates`` drops the id when it sorts, and ``Transcript`` does not
    carry one, but TargetScan needs a per-UTR identifier that ``project`` can map back to
    a transcript model. Same source, same filter and the same sort as that function, so
    the transcript set and its order are identical -- only the id is kept.
    """
    meta = pd.read_csv(F.min2_meta(), sep="\t")
    sub = meta if arm == "all" else meta[meta.gene_location == "3UTR"]
    out: dict[str, list[tuple[str, object]]] = {}
    for tid, g in sub[["transcript_id", "gene_id"]].drop_duplicates().itertuples(index=False):
        k = str(tid).split(".")[0]
        if k in T.tx:
            out.setdefault(str(g), []).append((k, T.tx[k]))
    return {g: sorted(v) for g, v in out.items()}


# --------------------------------------------------------------------- inputs
def utr3_sequence(tx, fa: Fasta) -> tuple[str, list[tuple[int, int]]]:
    """The spliced 3'UTR of *tx*, and its genomic spans in transcript order.

    Returned 5'->3' along the transcript, so position 1 of the string is the first base
    after the stop codon -- which is the frame TargetScan's UTR coordinates count in.
    """
    spans = tx.utr3()
    if not spans:
        return "", []
    spans = sorted(spans, reverse=tx.strand == "-")
    parts = []
    for lo, hi in spans:
        s = fa.fetch(tx.chrom, lo, hi)
        parts.append(revcomp(s) if tx.strand == "-" else s)
    return "".join(parts).upper(), spans


def orf_sequence(tx, fa: Fasta) -> str:
    """The spliced CDS of *tx*, 5'->3'. Empty when the model has no CDS."""
    if tx.cds_lo is None:
        return ""
    spans = [(max(lo, tx.cds_lo), min(hi, tx.cds_hi)) for lo, hi in tx.exons]
    spans = [(a, b) for a, b in spans if b > a]
    if not spans:
        return ""
    spans.sort(reverse=tx.strand == "-")
    parts = []
    for lo, hi in spans:
        s = fa.fetch(tx.chrom, lo, hi)
        parts.append(revcomp(s) if tx.strand == "-" else s)
    return "".join(parts).upper()


def utr_map(spans: list[tuple[int, int]], strand: str) -> np.ndarray:
    """Genomic coordinate of each UTR base, indexed 0-based along the transcript."""
    out = []
    for lo, hi in spans:
        r = range(lo, hi) if strand == "+" else range(hi - 1, lo - 1, -1)
        out.extend(r)
    return np.array(out, dtype=np.int64)


def cmd_prepare(arm: str) -> None:
    """Write TargetScan's five input files for the genes in this arm's scan space."""
    w = work_dir(arm)
    w.mkdir(parents=True, exist_ok=True)
    space, mirnas, _step, _bp = F.load_space(arm)
    T = Transcripts()
    cand = keyed_candidates(arm, T)
    seqs = {m: s for m, s in F.mirna_table().itertuples(index=False)}

    fa = Fasta()
    utr_rows, orf_rows, kept, idmap = [], [], 0, {}
    for g in sorted(space):
        for tid, tx in cand.get(g, ()):
            u, spans = utr3_sequence(tx, fa)
            if len(u) < F.WIN:                 # nothing a 50-nt window could sit in
                continue
            o = orf_sequence(tx, fa)
            # The UTR id must be shell-safe and contain no "|": the context++ script
            # interpolates it into a backticked shell command to run RNAplfold and to
            # grep that output, unquoted. A "|" there is read as a pipe, RNAplfold never
            # runs, no _lunp file is produced, and the script then falls back to SA = 0
            # on *every* site with nothing on stdout but "command not found" -- a
            # silently different model. The versionless ENST is unique across genes, so
            # it serves alone; `utr_index.tsv` carries the gene mapping.
            uid = str(tid)
            if not uid.isalnum():
                sys.exit(f"UTR id {uid!r} is not alphanumeric; it is passed to a shell "
                         f"unquoted by targetscan_70_context_scores.pl")
            idmap[uid] = (g, tid)
            utr_rows.append((uid, SPECIES, u))
            # An ORF row is required for every UTR row: the context++ script reads ORF
            # length and ORF 8mer count per transcript and treats a missing one as a
            # fatal mismatch rather than a zero.
            orf_rows.append((uid, SPECIES, o if o else "N"))
            kept += 1
    fa.close()
    if not utr_rows:
        sys.exit(f"arm {arm}: no 3'UTR long enough to scan -- was `froc_scan.py build` run?")

    with (w / "UTR_Sequences.txt").open("w") as fh:
        for r in utr_rows:
            fh.write("\t".join(r) + "\n")
    with (w / "ORF_Sequences.txt").open("w") as fh:
        for r in orf_rows:
            fh.write("\t".join(r) + "\n")

    # Affected isoform ratios. The context++ script hard-codes this filename and *dies*
    # if it cannot open it, even though a UTR absent from it is then defaulted to AIR 1
    # with a warning -- so the file has to exist, and writing our own is better than
    # shipping TargetScan's (whose UTRs are all absent from this analysis, which would
    # mean 100% warnings and leave the operative value implicit). One row per UTR,
    # spanning it whole, at 100 -- the file is in percent, so 100 is a ratio of 1. That
    # is correct by construction here: the scan space is a per-gene union of 3'UTRs, one
    # effective isoform, so every site is in every "isoform" there is. `project` asserts
    # the consequence, that weighted context++ equals context++.
    with (w / "All_cell_lines.AIRs.txt").open("w") as fh:
        for uid, _sp, seq in utr_rows:
            fh.write(f"{uid}\t1\t{len(seq)}\t100\n")

    # Each viral miRNA is its own family, keyed by its 7mer seed (nt 2-8) as
    # targetscan_70.pl expects, written in RNA alphabet as the mature-sequence files are.
    fam, ctx = [], []
    for m in mirnas:
        s = seqs[m].upper().replace("T", "U")
        fam.append((m, s[1:8], SPECIES))
        ctx.append((m, SPECIES, m, s))
    with (w / "miR_Family_info.txt").open("w") as fh:
        for r in fam:
            fh.write("\t".join(r) + "\n")
    with (w / "miR_for_context_scores.txt").open("w") as fh:
        for r in ctx:
            fh.write("\t".join(r) + "\n")

    pd.DataFrame([(k, *v) for k, v in idmap.items()],
                 columns=["utr_id", "gene_id", "transcript_id"]).to_csv(
        w / "utr_index.tsv", sep="\t", index=False)
    seedn = len({s for _, s, _ in fam})
    print(f"arm {arm}: {kept:,} transcript 3'UTRs over {len(space):,} genes, "
          f"{len(mirnas)} miRNAs ({seedn} distinct 7mer seeds)")
    print(f"  -> {w}")


# ------------------------------------------------------------------------ run
def _pixi(args: list[str], cwd: Path) -> None:
    man = F.ROOT / "dependencies" / "targetscan" / "pixi.toml"
    cmd = ["pixi", "run", "--frozen", "--manifest-path", str(man), *args]
    print("  $ " + " ".join(args), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def cmd_run(arm: str) -> None:
    """Run TargetScan's unmodified Perl over the prepared inputs."""
    w = work_dir(arm)
    if not (w / "UTR_Sequences.txt").exists():
        sys.exit(f"arm {arm}: run `prepare` first")
    for f in ("targetscan_70.pl", "targetscan_70_context_scores.pl",
              "targetscan_count_8mers.pl", "TA_SPS_by_seed_region.txt",
              "Agarwal_2015_parameters.txt"):
        src = TS_DIR / f
        if not src.exists():
            sys.exit(f"missing TargetScan release file {src}\n"
                     f"run: bash src/viral/fetch_data.sh")
        shutil.copy2(src, w / f)
        if f.endswith(".pl"):
            os.chmod(w / f, 0o755)

    # 1. sites
    _pixi(["perl", "targetscan_70.pl", "miR_Family_info.txt",
           "UTR_Sequences.txt", "ts70.out"], w)
    # 2. ORF 8mer counts. This also writes ORF_Sequences.lengths.txt, which step 4 reads:
    #    TargetScan's own script produces both from one pass, so the lengths are
    #    guaranteed consistent with the counts rather than recomputed here beside them.
    with (w / "ORF_8mer_counts.txt").open("w") as fh:
        subprocess.run(["pixi", "run", "--frozen", "--manifest-path",
                        str(F.ROOT / "dependencies" / "targetscan" / "pixi.toml"),
                        "perl", "targetscan_count_8mers.pl", "miR_Family_info.txt",
                        "ORF_Sequences.txt"],
                       cwd=w, check=True, stdout=fh)
    # 3. the BL_PCT file the context++ script expects, with PCT undefined (see docstring)
    src = pd.read_csv(w / "ts70.out", sep="\t", dtype=str).fillna("")
    bl = src.iloc[:, :11].copy()
    bl["Branch length score"] = "0"
    bl["Pct"] = "NA"
    bl["Conserved"] = "0"
    bl.to_csv(w / "ts70.BL_PCT.txt", sep="\t", index=False)
    # 4. context++
    _pixi(["perl", "targetscan_70_context_scores.pl", "miR_for_context_scores.txt",
           "UTR_Sequences.txt", "ts70.BL_PCT.txt", "ORF_Sequences.lengths.txt",
           "ORF_8mer_counts.txt", "context_scores.txt"], w)
    n = sum(1 for _ in (w / "context_scores.txt").open()) - 1
    # The site-accessibility term is the one input that fails *quietly*: if RNAplfold
    # cannot be run the script sets every SA contribution to 0 and carries on, which is
    # a different model from the one targetscan.org serves. So check the work it should
    # have left behind, and the column itself, rather than trusting the exit status.
    lunp = len(list((w / "RNAplfold_in_out").rglob("*_lunp")))
    sa = pd.read_csv(w / "context_scores.txt", sep="\t")["SA contribution"]
    if lunp == 0 or (sa == 0).all():
        sys.exit(f"RNAplfold produced {lunp} _lunp files and SA contribution is "
                 f"{'all zero' if (sa == 0).all() else 'non-zero'}: the accessibility "
                 f"term was skipped, so this is not the published context++ model. "
                 f"Check that RNAplfold is on PATH in dependencies/targetscan and that "
                 f"no UTR id contains a shell metacharacter.")
    print(f"arm {arm}: {n:,} scored sites, {lunp:,} RNAplfold outputs, "
          f"SA non-zero on {(sa != 0).mean():.1%} of sites")
    print(f"  -> {w / 'context_scores.txt'}")


# -------------------------------------------------------------------- project
def cmd_project(arm: str) -> None:
    """Map scored sites onto the scan grid and write `scores_<NAME>.npy`."""
    w = work_dir(arm)
    cs = w / "context_scores.txt"
    if not cs.exists():
        sys.exit(f"arm {arm}: run `run` first")
    key = F.require_space(arm)
    space, mirnas, step, _bp = F.load_space(arm)
    midx = {m: i for i, m in enumerate(mirnas)}
    genes, gi, ivi, mi, lo, n, off = F.groups_of(space, len(mirnas), step)
    gidx = {g: a for a, g in enumerate(genes)}
    blk = {(int(a), int(b), int(c)): k for k, (a, b, c) in enumerate(zip(gi, ivi, mi))}

    df = pd.read_csv(cs, sep="\t")
    df = df[df["Site Type"].astype(str).isin(SCORED_SITES)]
    if df.empty:
        sys.exit(f"no sites of classes {SCORED_SITES} in {cs}")
    # AIR = 1 by construction, so the weighted and unweighted columns must agree.
    d = (df["context++ score"] - df["weighted context++ score"]).abs().max()
    if d > 1e-6:
        sys.exit(f"weighted and unweighted context++ differ by {d:g}: AIRs were applied, "
                 f"so the per-gene-union assumption in the docstring does not hold")

    idx = pd.read_csv(w / "utr_index.tsv", sep="\t")
    uid2 = {r.utr_id: (r.gene_id, r.transcript_id) for r in idx.itertuples(index=False)}
    T = Transcripts()
    fa = Fasta()
    # Genomic coordinate of every UTR base, per transcript, cut once.
    umap: dict[str, np.ndarray] = {}
    for uid, (_g, tid) in uid2.items():
        tx = T.tx.get(str(tid).split(".")[0])
        if tx is None:
            continue
        _u, spans = utr3_sequence(tx, fa)
        if spans:
            umap[uid] = utr_map(sorted(spans, reverse=tx.strand == "-"), tx.strand)
    fa.close()

    s = np.full(int(off[-1]), NO_SITE, dtype=np.float32)
    ivs_of = {g: space[g][2] for g in genes}
    col_uid = df.columns[0]              # "Gene ID": the UTR id written by `prepare`
    rec = zip(df[col_uid].astype(str), df["Mirbase ID"].astype(str),
              df["UTR start"].astype(int), df["UTR end"].astype(int),
              df["context++ score"].astype(float))
    placed = skipped = 0
    reasons: collections.Counter = collections.Counter()
    for uid, mir, a1, b1, ctx in rec:
        g, _tid = uid2.get(uid, (None, None))
        m = umap.get(uid)
        if g is None or g not in gidx:
            skipped += 1
            reasons.update(["unknown UTR id"])
            continue
        if mir not in midx:
            skipped += 1
            reasons.update(["miRNA not in scan space"])
            continue
        if m is None:
            skipped += 1
            reasons.update(["no transcript model"])
            continue
        # TargetScan's UTR start/end are 1-based inclusive over the ungapped UTR.
        if not (1 <= a1 <= b1 <= len(m)):
            skipped += 1
            reasons.update(["site outside the UTR"])
            continue
        gp = m[a1 - 1:b1]
        a, b = int(gp.min()), int(gp.max()) + 1      # genomic half-open span
        # Same attribution rule as froc_scan.index_arm (see docstring).
        c_lo, c_hi = b - F.WIN // 2, a + F.WIN // 2
        val = np.float32(-ctx)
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
    print(f"arm {arm}: placed {placed:,} of {placed + skipped:,} scored sites")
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
