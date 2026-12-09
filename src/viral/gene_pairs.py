#!/usr/bin/env python3
"""Gene-level viral miRNA -> human gene pairs, for the transcript-ranking arm.

Why a second task shape. Every other set in ``src/viral/`` asks "is this 50-nt window a
target site for this miRNA?", which needs coordinates. Most published viral miRNA target
evidence has none: it is a list of (miRNA, gene) pairs. That evidence supports a different
and arguably more useful question -- **given a gene, is it a target of this miRNA at all?**
-- which this arm answers by scoring every window of the gene's 3'UTR and taking the best.

What this is NOT built on, and why
----------------------------------
The intended source was **VIRmiRNA/VIRmiRtar** (7,283 experimentally supported pairs over
44-50 viruses), the only resource that reaches **HCMV, HSV-1 and HIV-1** -- the viruses
this benchmark cannot otherwise touch, since no CLASH or CLIP data exists for them. It is
unobtainable. All three canonical hosts resolve in DNS and refuse the connection
(``crdd.osdd.net`` 14.139.234.84, ``bioinfo.imtech.res.in`` 14.139.234.92,
``webs.iiitd.edu.in/raghava/virmirna`` 404); the download is a POST to a dead
``download_data.php``; the Internet Archive holds the page but not the ``vmt.tsv`` payload;
Europe PMC mirrors no supplementary file for PMC4224276; and ViRBase v3.0, which
re-publishes VIRmiRNA, answers 416 or redirect-loops on every path. Do not re-run that
search -- it cost real time once.

So this arm is built on what is reachable: the hybrid tables of Ungerleider et al. 2021
(PLoS Pathog, PMID 33956915), sheet-per-dataset in ``ppat.1009217.s015.xlsx``. They are
pair-level -- ``microRNA | mRNA | Hybrid Counts per Million | Predicted Binding Energy |
mRNA expression | microRNA expression | Targeting efficacy`` -- with no coordinates, which
is exactly the evidence shape this arm wants, and they carry hybrid read support so the
pairs can be ranked by how well attested they are.

**The cost of the substitution is coverage, and it is not small:** EBV and KSHV only. The
question "does MRESeeker generalise beyond gammaherpesviruses" stays unanswered, and no
reachable dataset answers it.

MHV68's sheet is read and reported but excluded by default: its targets are mouse genes,
and this benchmark's windows come from hg38.

    python3 src/viral/gene_pairs.py        # -> data/viral/gene_pairs.tsv
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from microt_sites import sheet_rows      # noqa: E402  (hand-rolled xlsx reader, no openpyxl)

ROOT = _HERE.parent.parent

# sheet name -> (dataset label, host species, viral prefix)
SHEETS = {
    "SNU719 EBV hybrids":     ("SNU719", "Homo sapiens", "ebv-"),
    "Akata EBV hybrids":      ("Akata", "Homo sapiens", "ebv-"),
    "TIVE-LTC KSHV hybrids":  ("TIVE-LTC", "Homo sapiens", "kshv-"),
    "HE2.1 MHV68 hybrids":    ("HE2.1", "Mus musculus", "mghv-"),
}
FIELDS = ["mirna_name", "gene_name", "virus", "dataset", "hybrid_cpm", "mfe",
          "mrna_tpm", "mirna_cpm", "targeting_efficacy"]


def virus_of(mirna: str) -> str:
    m = mirna.lower()
    for pre, v in (("ebv-", "EBV"), ("kshv-", "KSHV"), ("mghv-", "MHV68"),
                   ("mmu-", "host"), ("hsa-", "host")):
        if m.startswith(pre):
            return v
    return "other"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xlsx",
                    default=f"{ROOT}/data/viral/hyb/ebv/ppat.1009217.s015.xlsx")
    ap.add_argument("--out", default=f"{ROOT}/data/viral/gene_pairs.tsv")
    ap.add_argument("--viruses", default="EBV,KSHV",
                    help="Which viruses to keep. MHV68 is mouse-targeted, so it is out "
                         "by default -- the windows here are cut from hg38.")
    args = ap.parse_args()

    xlsx = Path(args.xlsx)
    if not xlsx.exists():
        sys.exit(f"ERROR: {xlsx} not found -- run `bash src/viral/fetch_data.sh`")
    keep = {v.strip() for v in args.viruses.split(",") if v.strip()}

    # (miRNA, gene) -> best-attested row. The same pair appears in several datasets; keep
    # the highest hybrid CPM and record how many datasets saw it, which is the only
    # replication signal this table offers.
    best: dict[tuple[str, str], dict] = {}
    seen_in: Counter = Counter()
    per_sheet: Counter = Counter()
    viruses: Counter = Counter()

    for sheet, (label, species, _pre) in SHEETS.items():
        try:
            rows = sheet_rows(xlsx, sheet)
        except SystemExit:
            print(f"  sheet {sheet!r} absent -- skipped")
            continue
        head = [h.strip() for h in rows[0]]
        col = {h: i for i, h in enumerate(head)}
        need = ["microRNA", "mRNA"]
        if any(n not in col for n in need):
            sys.exit(f"ERROR: sheet {sheet!r} header is {head}, expected {need}")

        def val(r, name):
            i = col.get(name)
            return r[i].strip() if i is not None and i < len(r) else ""

        for r in rows[1:]:
            mirna, gene = val(r, "microRNA"), val(r, "mRNA")
            if not mirna or not gene:
                continue
            v = virus_of(mirna)
            viruses[v] += 1
            per_sheet[label] += 1
            if v not in keep:
                continue
            cpm = val(r, "Hybrid Counts per Million")
            rec = {"mirna_name": mirna, "gene_name": gene, "virus": v, "dataset": label,
                   "hybrid_cpm": cpm, "mfe": val(r, "Predicted Binding Energy"),
                   "mrna_tpm": val(r, "mRNA expression (t.p.m.)"),
                   "mirna_cpm": val(r, "microRNA expression (c.p.m.)"),
                   "targeting_efficacy": val(r, "Targeting efficacy")}
            k = (mirna, gene)
            seen_in[k] += 1
            prev = best.get(k)
            try:
                better = prev is None or float(cpm or 0) > float(prev["hybrid_cpm"] or 0)
            except ValueError:
                better = prev is None
            if better:
                best[k] = rec

    print(f"rows per sheet: {dict(per_sheet)}")
    print(f"miRNA origin of every row: {dict(viruses)}")
    out = [dict(r, n_datasets=seen_in[(r['mirna_name'], r['gene_name'])])
           for r in best.values()]
    out.sort(key=lambda r: (r["virus"], r["mirna_name"], r["gene_name"]))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS + ["n_datasets"], delimiter="\t",
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(out)

    print(f"\nwrote {len(out)} distinct (viral miRNA, gene) pairs -> {args.out}")
    for v in sorted(keep):
        sub = [r for r in out if r["virus"] == v]
        print(f"  {v:<6} {len(sub):>6} pairs, "
              f"{len({r['mirna_name'] for r in sub}):>3} miRNAs, "
              f"{len({r['gene_name'] for r in sub}):>6} genes")
    rep = sum(1 for r in out if r["n_datasets"] > 1)
    print(f"  seen in more than one dataset: {rep} ({rep / max(len(out), 1):.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
