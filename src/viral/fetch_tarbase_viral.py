#!/usr/bin/env python3
"""Harvest every EBV/KSHV miRNA -> human binding site from DIANA-TarBase v9.0.

This is the positives half of the viral benchmark. It walks the TarBase REST API
(see ``tarbase_api.py``) in four steps:

  1. enumerate viral miRNA names   (from miRBase mature.fa -- see below)
  2. per miRNA, every gene-level pair with its ``interaction_ids``
  3. per pair, the experimental setups behind it (method, cell line, publication)
  4. per setup, the exact MRE coordinates

Step 4 is the only place binding-site coordinates exist: the bulk CSV export
(``api/get_all_interactions/``) carries neither coordinates nor method.

Method filtering is done **here**, not server-side, because the API's
``experimentalMethod`` filter is a no-op (see ``tarbase_api`` docstring).

The miRNA names come from **miRBase**, not from TarBase's autocomplete. The
autocomplete caps every answer at 20 hits, so enumerating EBV's 44 miRNAs through it
needs prefix expansion, and the obvious recursion over an alphabet is combinatorially
hopeless. miRBase v22.1 -- which is the release TarBase v9.0 itself annotates against --
lists exactly 44 EBV and 25 KSHV mature miRNAs, so it is both cheaper and more defensible
as the enumeration source. Run ``bash src/viral/fetch_data.sh`` first.

Host control
------------
The same two qCLASH studies profiled the *host* miRNAs in the same libraries, so TarBase
carries human sites processed identically to the viral ones. Harvesting a sample of those
answers the question that decides whether the viral result means anything: does MRESeeker
fail on viral miRNAs, or on TarBase qCLASH MREs in general?

    python3 src/viral/fetch_tarbase_viral.py --mirna-list src/viral/host_control_mirnas.txt \
        --max-pairs 300 --out data/viral/tarbase_host_sites.tsv

``--max-pairs`` takes a seeded random subsample of a miRNA's pairs: a well-studied human
miRNA has thousands, and the control needs a few hundred sites, not all of them.

``--pubmed`` is what makes that crawl affordable. A human miRNA carries evidence from
dozens of publications, and the site lookup -- the expensive third call -- would run for
every one of them: in an unfiltered trial only 936 of 18 850 harvested rows (5%) came from
the two qCLASH studies. Filtering at the setup level, before the site call, skips the
other 95% of the requests.

Usage
-----
    python3 src/viral/fetch_tarbase_viral.py --out data/viral/tarbase_viral_sites.tsv

Long run: tens of thousands of requests. Use nohup, and re-run freely -- every
response is cached under data/viral/cache/ so a resumed crawl costs nothing.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from tarbase_api import Tarbase  # noqa: E402

ROOT = _HERE.parent.parent

# Chimera-derived methods: what MRESeeker is trained on, and what microT-CNN's viral
# evaluation used. Everything else is kept but flagged, never mixed into the primary set.
#
# TarBase spells the viral chimeric method **"qCLASH"**, not "CLASH" -- a census over
# eight viral miRNAs returned only {PAR-CLIP: 468, qCLASH: 77}. Filtering on "CLASH"
# alone yields an empty primary set, silently. The two qCLASH sources are Ungerleider
# 2021 (EBV) and Gay 2018 (KSHV): exactly the studies behind microT-CNN's viral set.
CHIMERIC_METHODS = {"qCLASH", "CLASH", "Chimeric fragments"}

FIELDS = ["mirna_name", "mirna_id", "gene_name", "gene_id", "chromosome", "mre_start",
          "mre_end", "strand", "gene_location", "transcript_id", "regulation", "validation",
          "method", "method_type", "cell_line", "tissue", "treatment", "pubmed_id", "year",
          "first_author", "mre_id", "species", "micro_tscore", "is_chimeric"]


def mirbase_viral(fasta: Path, prefixes: tuple[str, ...]) -> list[tuple[str, str]]:
    """``(name, MIMAT accession)`` for every mature miRNA of the given organisms."""
    out = []
    for line in fasta.read_text().splitlines():
        if not line.startswith(">"):
            continue
        parts = line[1:].split()
        if parts[0].startswith(prefixes):
            out.append((parts[0], parts[1]))
    return sorted(set(out))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=f"{ROOT}/data/viral/tarbase_viral_sites.tsv")
    ap.add_argument("--cache", default=f"{ROOT}/data/viral/cache")
    ap.add_argument("--mature-fa", default=f"{ROOT}/data/viral/ref/mature.fa",
                    help="miRBase mature.fa (bash src/viral/fetch_data.sh).")
    ap.add_argument("--prefixes", default="ebv-,kshv-",
                    help="miRBase organism prefixes to crawl (comma-separated).")
    ap.add_argument("--mirna-list", default="",
                    help="Skip miRBase and read one miRNA name per line from here.")
    ap.add_argument("--limit-mirnas", type=int, default=0,
                    help="Crawl only the first N miRNAs (smoke test).")
    ap.add_argument("--pubmed", default="",
                    help="Comma-separated PMIDs. Only setups from these publications have "
                         "their binding sites fetched -- the expensive call. Leave empty "
                         "for all. The host control passes the two qCLASH studies.")
    ap.add_argument("--max-pairs", type=int, default=0,
                    help="Seeded random subsample of each miRNA's pairs (0 = all). "
                         "For the host control, where a human miRNA has thousands.")
    ap.add_argument("--delay", type=float, default=0.08)
    ap.add_argument("--max-requests", type=int, default=0)
    args = ap.parse_args()

    tb = Tarbase(args.cache, delay=args.delay, max_requests=args.max_requests)
    want_pmid = {x.strip() for x in args.pubmed.split(",") if x.strip()}

    if args.mirna_list:
        mirnas = [l.strip() for l in Path(args.mirna_list).read_text().splitlines()
                  if l.strip() and not l.lstrip().startswith("#")]
    else:
        fa = Path(args.mature_fa)
        if not fa.exists():
            sys.exit(f"ERROR: {fa} not found -- run `bash src/viral/fetch_data.sh` first.")
        pairs = mirbase_viral(fa, tuple(args.prefixes.split(",")))
        mirnas = [n for n, _ in pairs]
    if args.limit_mirnas:
        mirnas = mirnas[:args.limit_mirnas]
    print(f"{len(mirnas)} miRNAs to crawl: {', '.join(mirnas[:6])}"
          f"{' ...' if len(mirnas) > 6 else ''}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows, n_pairs, n_sites = [], 0, 0

    for i, mirna in enumerate(mirnas, 1):
        pairs = tb.interactions(mirna)
        if args.max_pairs and len(pairs) > args.max_pairs:
            # Seeded on the miRNA name, so the subsample is the same on every re-run.
            random.Random(mirna).shuffle(pairs)
            pairs = pairs[:args.max_pairs]
        n_pairs += len(pairs)
        for pair in pairs:
            ids = pair.get("interaction_ids") or ""
            if not ids:
                continue
            for setup in tb.setups(ids):
                if want_pmid and str(setup.get("pubmed_id")) not in want_pmid:
                    continue          # skip the site lookup entirely: 95% of the cost
                chim = setup.get("method") in CHIMERIC_METHODS
                for site in tb.sites(ids, setup):
                    n_sites += 1
                    rows.append({
                        "mirna_name": pair["mirna_name"], "mirna_id": pair["mirna_id"],
                        "gene_name": pair["gene_name"], "gene_id": pair["gene_id"],
                        "chromosome": site.get("chromosome"),
                        "mre_start": site.get("mre_start"), "mre_end": site.get("mre_end"),
                        "strand": site.get("strand"),
                        "gene_location": site.get("gene_location"),
                        "transcript_id": site.get("transcript_id"),
                        "regulation": site.get("regulation"),
                        "validation": site.get("validation"),
                        "method": setup.get("method"), "method_type": setup.get("method_type"),
                        "cell_line": setup.get("cell_line"), "tissue": setup.get("tissue"),
                        "treatment": setup.get("treatment"),
                        "pubmed_id": setup.get("pubmed_id"), "year": setup.get("year"),
                        "first_author": setup.get("first_author"),
                        "mre_id": site.get("mre_id"),
                        # Target species. TarBase also holds mouse targets (MHV68), so
                        # build_windows.py filters on this before cutting hg38 windows.
                        "species": site.get("species"),
                        # micro_tscore is a DIANA-microT *prediction*, not evidence. Carried
                        # for reference only -- it must never enter site selection.
                        "micro_tscore": pair.get("micro_tscore"),
                        "is_chimeric": int(chim),
                    })
        print(f"[{i}/{len(mirnas)}] {mirna:28} pairs={len(pairs):>5} "
              f"sites so far={n_sites:>7} req={tb.n_requests} cached={tb.n_hits}", flush=True)
        # Write as we go, so a killed crawl still leaves a usable file.
        with out_path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS, delimiter="\t", extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    chim = sum(r["is_chimeric"] for r in rows)
    print(f"\n{len(rows)} site rows from {n_pairs} pairs -> {out_path}")
    print(f"  chimera-derived (CLASH / Chimeric fragments): {chim}")
    print(f"  other methods (PAR-CLIP, HITS-CLIP, ...):     {len(rows) - chim}")
    print(f"  requests={tb.n_requests} cache hits={tb.n_hits}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
