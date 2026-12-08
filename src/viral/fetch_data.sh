#!/usr/bin/env bash
# Everything src/viral/ needs that is not in the repo.
#
#   bash src/viral/fetch_data.sh
#
# Writes into data/viral/ref/. Re-running is cheap: existing files are kept.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REF="$ROOT/data/viral/ref"
mkdir -p "$REF"

# 1. miRBase mature sequences (v22.1). Source of both the viral miRNA sequences and
#    the list of EBV/KSHV miRNA names the TarBase crawl iterates over.
if [[ ! -s "$REF/mature.fa" ]]; then
  echo "-> miRBase mature.fa"
  curl -fsSL -o "$REF/mature.fa.tmp" "https://www.mirbase.org/download/mature.fa"
  mv "$REF/mature.fa.tmp" "$REF/mature.fa"
fi
n=$(grep -cE '^>(ebv|kshv)-' "$REF/mature.fa")
echo "   mature.fa: $(grep -c '^>' "$REF/mature.fa") entries, $n of them EBV/KSHV"
[[ "$n" -ge 60 ]] || { echo "ERROR: expected >=60 viral entries, got $n" >&2; exit 1; }

# 2. The human genome. Not downloaded -- it is 3 GB and already on this machine.
#    Override with MRESEEKER_HG38 if it lives somewhere else.
HG38="${MRESEEKER_HG38:-/mnt/raid1/rafail/aluaca/ref/GRCh38.primary_assembly.genome.fa}"
if [[ -s "$HG38" && -s "$HG38.fai" ]]; then
  echo "   hg38: $HG38 (indexed)"
else
  cat >&2 <<MSG
ERROR: no indexed GRCh38 FASTA at
  $HG38
Set MRESEEKER_HG38, or fetch one:
  curl -fL https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_47/GRCh38.primary_assembly.genome.fa.gz \\
    | gunzip > GRCh38.primary_assembly.genome.fa && samtools faidx GRCh38.primary_assembly.genome.fa
Chromosome names must be chr-prefixed, as TarBase's coordinates are.
MSG
  exit 1
fi
# --- microT-CNN's own viral evaluation set -----------------------------------
# The 2789 EBV/KSHV binding sites the paper reports recall on, with hg38 coordinates,
# are the "Figure4" sheet of its supplementary data table (CC BY).
#
# Why Europe PMC and not the obvious sources: PMC serves the file behind a JavaScript
# bot wall that returns an HTML "Preparing to download" stub under any plain client, and
# the publisher's CDN needs a signed query string and answers 403 without one. Europe PMC
# mirrors the same open-access files and serves them to a plain GET, as a zip of all of
# them. Verify with the row counts microt_sites.py checks, not with the file size.
SUPP="$REF/supplementary_data_table_bbae678.xlsx"
if [ -s "$SUPP" ]; then
  echo "have $SUPP"
else
  echo "fetching microT-CNN supplementary data (Europe PMC, PMC11685103) ..."
  tmp="$(mktemp -d)"
  curl -fsSL -o "$tmp/supp.zip" \
    "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11685103/supplementaryFiles"
  unzip -q -o -j "$tmp/supp.zip" "supplementary_data_table_bbae678.xlsx" -d "$REF"
  rm -rf "$tmp"
  [ -s "$SUPP" ] || { echo "ERROR: supplementary table not in the Europe PMC zip" >&2; exit 1; }
  echo "  -> $SUPP"
fi

echo "OK"
