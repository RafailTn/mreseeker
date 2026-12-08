#!/usr/bin/env python3
"""microT-CNN's *own* viral evaluation set, converted to the schema of this benchmark.

The paper reports recall on "2789 EBV- and KSHV-derived (q)CLASH-supported miRNA binding
sites ... corresponding to 2243 virus-encoded miRNA-gene interactions" from 23 viral
miRNAs. Those exact sites, with hg38 coordinates, are the ``Figure4`` sheet of the
article's supplementary data table -- so the recall comparison does not have to be
approximate after all. On their set we and they divide by the same denominator.

The file is open access (CC BY) but is served from behind a bot wall at PMC and needs a
signed URL at the publisher's CDN. Europe PMC mirrors it, which is what fetch_data.sh uses:

    https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11685103/supplementaryFiles

What the sheet does **not** carry is microT-CNN's per-site score: no sheet in the workbook
does. So this still cannot become a per-site score comparison -- their published recall is
the only number of theirs available, and it remains on their score scale, not ours. What it
buys is a shared set of sites, which is what makes our recall and theirs comparable at all.

    python3 src/viral/microt_sites.py            # -> data/viral/microt_sites.tsv

Output is the column set build_windows.py reads, so the rest of the pipeline is unchanged:

    python3 src/viral/build_windows.py --sites data/viral/microt_sites.tsv \
        --out data/viral/microt_positives.tsv --meta data/viral/microt_meta.tsv
"""
from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent.parent
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
SHEET = "Figure4"


def sheet_rows(xlsx: Path, name: str) -> list[list[str]]:
    """Read one worksheet. Hand-rolled so the benchmark needs no openpyxl."""
    z = zipfile.ZipFile(xlsx)
    shared: list[str] = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).iter(NS + "si"):
            shared.append("".join(t.text or "" for t in si.iter(NS + "t")))
    book = z.read("xl/workbook.xml").decode("utf8", "replace")
    rels = dict(re.findall(r'Id="([^"]+)"[^>]*Target="([^"]+)"',
                           z.read("xl/_rels/workbook.xml.rels").decode("utf8", "replace")))
    target = {m.group(1): rels[m.group(2)]
              for m in re.finditer(r'<sheet[^>]*name="([^"]+)"[^>]*r:id="([^"]+)"', book)}
    if name not in target:
        sys.exit(f"ERROR: no sheet {name!r} in {xlsx} (have {sorted(target)})")
    out = []
    for r in ET.fromstring(z.read("xl/" + target[name].lstrip("/"))).iter(NS + "row"):
        vals = []
        for c in r.iter(NS + "c"):
            v, t = c.find(NS + "v"), c.get("t")
            if t == "inlineStr":
                vals.append("".join(e.text or "" for e in c.iter(NS + "t")))
            elif v is None:
                vals.append("")
            elif t == "s":
                vals.append(shared[int(v.text)])
            else:
                vals.append(v.text or "")
        out.append(vals)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xlsx",
                    default=f"{ROOT}/data/viral/ref/supplementary_data_table_bbae678.xlsx",
                    help="The article's supplementary data table (bash src/viral/fetch_data.sh).")
    ap.add_argument("--out", default=f"{ROOT}/data/viral/microt_sites.tsv")
    args = ap.parse_args()

    xlsx = Path(args.xlsx)
    if not xlsx.exists():
        sys.exit(f"ERROR: {xlsx} not found -- run `bash src/viral/fetch_data.sh` first.")

    rows = sheet_rows(xlsx, SHEET)
    hdr, body = rows[0], rows[1:]
    col = {h: i for i, h in enumerate(hdr)}
    for need in ("Chromosome", "Start", "End", "Strand", "MIMAT", "miRNA name",
                 "Gene ID", "Gene Name", "Transcript ID", "CDS_UTR", "Virus"):
        if need not in col:
            sys.exit(f"ERROR: supplementary sheet is missing column {need!r}; got {hdr}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["mirna_name", "mirna_id", "gene_name", "gene_id", "chromosome", "mre_start",
              "mre_end", "strand", "gene_location", "transcript_id", "method", "method_type",
              "cell_line", "tissue", "treatment", "pubmed_id", "year", "first_author",
              "mre_id", "species", "micro_tscore", "is_chimeric"]
    seen, n = set(), 0
    with out.open("w") as fh:
        fh.write("\t".join(fields) + "\n")
        for i, r in enumerate(body):
            # Excel stores these as floats ("2.8642882E7"); int(float(...)) is exact here
            # because the values are far below 2^53.
            start, end = int(float(r[col["Start"]])), int(float(r[col["End"]]))
            # Their "+"/"-" becomes TarBase's "Plus"/"Minus", the vocabulary build_windows
            # already cuts on, so one convention covers both arms.
            strand = {"+": "Plus", "-": "Minus"}.get(r[col["Strand"]].strip())
            if strand is None:
                sys.exit(f"ERROR: unexpected strand {r[col['Strand']]!r} on row {i + 2}")
            # UTR3 -> 3UTR, matching TarBase's gene_location vocabulary, so the region
            # strata of this arm and the TarBase arm mean the same thing.
            region = {"UTR3": "3UTR", "CDS": "CDS"}.get(r[col["CDS_UTR"]].strip(),
                                                        r[col["CDS_UTR"]].strip())
            key = (r[col["MIMAT"]], r[col["Chromosome"]], start, end, strand)
            seen.add(key)
            rec = {
                "mirna_name": r[col["miRNA name"]], "mirna_id": r[col["MIMAT"]],
                "gene_name": r[col["Gene Name"]], "gene_id": r[col["Gene ID"]],
                "chromosome": r[col["Chromosome"]], "mre_start": start, "mre_end": end,
                "strand": strand, "gene_location": region,
                "transcript_id": r[col["Transcript ID"]],
                # The sheet is already the chimera-derived (q)CLASH set the paper describes,
                # so every row is chimeric by construction and build_windows' method filter
                # is a no-op here. Recorded as qCLASH to keep the two arms' columns aligned.
                "method": "qCLASH", "method_type": "chimeric",
                "cell_line": "", "tissue": "", "treatment": "",
                "pubmed_id": "", "year": "", "first_author": "",
                "mre_id": f"microt_{i}",
                "species": "Homo sapiens",
                "micro_tscore": "", "is_chimeric": 1,
            }
            fh.write("\t".join(str(rec[f]) for f in fields) + "\n")
            n += 1

    virus = {}
    for r in body:
        virus[r[col["Virus"]]] = virus.get(r[col["Virus"]], 0) + 1
    pairs = len({(r[col["miRNA name"]], r[col["Gene ID"]]) for r in body})
    mirnas = len({r[col["miRNA name"]] for r in body})
    print(f"{n} sites -> {out}")
    print(f"  {len(seen)} unique (miRNA, locus); {pairs} miRNA-gene pairs; {mirnas} miRNAs")
    print(f"  virus: {virus}")
    # The paper's Results quote 2789 / 2243 / 23. If these drift, the supplementary file
    # changed and every recall comparison against the paper needs re-checking.
    if (n, pairs, mirnas) != (2789, 2243, 23):
        print(f"  WARNING: expected 2789 sites / 2243 pairs / 23 miRNAs, as the paper's "
              f"Results state; got {n} / {pairs} / {mirnas}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
