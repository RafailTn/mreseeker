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
  curl -fsSL --retry 3 --retry-delay 2 -o "$REF/mature.fa.tmp" "https://www.mirbase.org/download/mature.fa"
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
  curl -fsSL --retry 3 --retry-delay 2 -o "$tmp/supp.zip" \
    "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11685103/supplementaryFiles"
  unzip -q -o -j "$tmp/supp.zip" "supplementary_data_table_bbae678.xlsx" -d "$REF"
  rm -rf "$tmp"
  [ -s "$SUPP" ] || { echo "ERROR: supplementary table not in the Europe PMC zip" >&2; exit 1; }
  echo "  -> $SUPP"
fi

# --- the qCLASH hybrid arm ----------------------------------------------------
# The least-processed form this evidence exists in: the authors' own chimeric-read calls,
# upstream of TarBase's curation and of microT-CNN's Hyb+RNAup filtering. Nine `.hyb`
# tables from GEO GSE101978 (Gay et al. 2018): three uninfected (UI), three wild-type KSHV
# (WT) and three with a mutant lacking miR-K12-11/11* (D11). The last two groups are the
# point -- see src/viral/hyb_sites.py for what they buy.
#
# ~241 MB. Downloaded data is untrusted, so it gets its own directory and nothing is run
# from inside it.
HYB="$ROOT/data/viral/hyb/kshv"
mkdir -p "$HYB"
hyb_names=(GSM2720017_UI_BR1 GSM2720018_UI_BR2 GSM2720019_UI_BR3
           GSM2720020_WT_BR1 GSM2720021_WT_BR2 GSM2720022_WT_BR3
           GSM2720023_D11_BR1 GSM2720024_D11_BR2 GSM2720025_D11_BR3)
for n in "${hyb_names[@]}"; do
  f="$HYB/$n.hyb.txt.gz"
  if [[ -s "$f" ]]; then continue; fi
  echo "-> GSE101978 $n"
  gsm="${n%%_*}"
  curl -fsSL --retry 3 -o "$f.tmp" \
    "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM2720nnn/$gsm/suppl/$n.hyb.txt.gz"
  mv "$f.tmp" "$f"
done
nh=$(ls -1 "$HYB"/*.hyb.txt.gz 2>/dev/null | wc -l)
echo "   qCLASH hybrids: $nh/9 files in $HYB"
[[ "$nh" -eq 9 ]] || { echo "ERROR: expected 9 .hyb files, got $nh" >&2; exit 1; }
# Format assertion, not a size check: 15 tab-separated fields and no header.
# The `|| true` inside the group is load-bearing: awk exits after the first record, zcat
# then dies of SIGPIPE, and under `set -o pipefail` that would abort the whole script.
nf=$( { gzip -cd "$HYB/GSM2720020_WT_BR1.hyb.txt.gz" 2>/dev/null || true; } \
      | awk -F'\t' 'NR==1{print NF; exit}')
[[ "$nf" -ge 15 ]] || { echo "ERROR: .hyb has $nf fields, expected >=15" >&2; exit 1; }

# --- the gene-level arm -------------------------------------------------------
# Sheet-per-dataset hybrid tables from Ungerleider et al. 2021 (PLoS Pathog, PMID
# 33956915): (miRNA, gene) pairs with hybrid counts, no coordinates. That is the evidence
# shape the gene-level arm wants. Same Europe PMC route as the microT-CNN table above,
# for the same reason.
#
# This is a SUBSTITUTE, and a lossy one. The arm was meant to run on VIRmiRNA/VIRmiRtar,
# the only resource covering HCMV, HSV-1 and HIV-1. Every host of it is dead -- see the
# "VIRmiRNA" trap in results/viral/README.md before spending any time looking for it.
EBV="$ROOT/data/viral/hyb/ebv"
mkdir -p "$EBV"
if [ -s "$EBV/ppat.1009217.s015.xlsx" ]; then
  echo "   have $EBV/ppat.1009217.s015.xlsx"
else
  echo "-> Ungerleider 2021 hybrid tables (Europe PMC, PMC8130916)"
  tmp="$(mktemp -d)"
  curl -fsSL --retry 3 --retry-delay 2 -o "$tmp/supp.zip" \
    "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8130916/supplementaryFiles"
  unzip -q -o -j "$tmp/supp.zip" "ppat.1009217.s015.xlsx" -d "$EBV"
  rm -rf "$tmp"
  [ -s "$EBV/ppat.1009217.s015.xlsx" ] || {
    echo "ERROR: s015.xlsx not in the Europe PMC zip" >&2; exit 1; }
fi

# --- the data deposit ---------------------------------------------------------
# Four files cannot be rebuilt from any public source (see "Data availability" in
# results/viral/README.md for why):
#
#   data/mirbench_orig/manakov_{test,leftout}.tsv  re-centred, ARTIFACT-dropped
#       derivatives of the miRBench v6 splits -- NOT the public Zenodo files; the
#       test split shares only ~177k of its 324 171 rows with the published copy
#   data/viral/tarbase_{viral,host}_sites.tsv      output of a two-step crawl of a
#       TarBase v9 API host that will not outlive publication
#
# They are deposited, together with the derived site sets and the prediction caches
# that make verification cheap, at Zenodo 10.5281/zenodo.25053508 (CC-BY-4.0, 78 MB).
# Downloaded only when one of them is missing. The checksum is verified before the
# archive is opened; the archive expands to data/ under the repository root.
# Set MRESEEKER_VIRAL_DEPOSIT to a local copy of the tarball to skip the download.
DEP_DOI="10.5281/zenodo.25053508"
DEP_URL="https://zenodo.org/records/25053508/files/mreseeker_viral_data_v1.tar.gz"
DEP_SHA="e46dc1bea7921137b2535ca471babc81050484bca24c464afc0efe772de76b48"
need_dep=0
for f in data/mirbench_orig/manakov_test.tsv data/mirbench_orig/manakov_leftout.tsv \
         data/viral/tarbase_viral_sites.tsv data/viral/tarbase_host_sites.tsv; do
  [[ -s "$ROOT/$f" ]] || need_dep=1
done
if [[ "$need_dep" == 1 ]]; then
  TAR="${MRESEEKER_VIRAL_DEPOSIT:-$ROOT/data/viral/mreseeker_viral_data_v1.tar.gz}"
  if [[ ! -s "$TAR" ]]; then
    echo "-> data deposit $DEP_DOI (78 MB)"
    mkdir -p "$(dirname "$TAR")"
    if ! curl -fL --retry 3 --retry-delay 2 --progress-bar -o "$TAR.part" "$DEP_URL?download=1"; then
      rm -f "$TAR.part"
      cat >&2 <<MSG
ERROR: could not download the data deposit from
  https://doi.org/$DEP_DOI
Download mreseeker_viral_data_v1.tar.gz by hand and either unpack it at
  $ROOT
or point MRESEEKER_VIRAL_DEPOSIT at the tarball and re-run this script.
MSG
      exit 1
    fi
    mv "$TAR.part" "$TAR"
  fi
  got=$(sha256sum "$TAR" | cut -d' ' -f1)
  if [[ "$got" != "$DEP_SHA" ]]; then
    echo "ERROR: deposit checksum mismatch for $TAR" >&2
    echo "  expected $DEP_SHA" >&2
    echo "  got      $got" >&2
    echo "Delete it and re-run, or check the Zenodo record for a newer version." >&2
    exit 1
  fi
  echo "   deposit sha256 OK; unpacking into $ROOT/data/"
  tar -xzf "$TAR" -C "$ROOT"
fi

# --- the EBV CLASH deposit (R2) ------------------------------------------------
# The EBV arm starts from raw CLASH reads (SRA, 22 GB over six runs) because GEO's
# processed files for GSE147228 carry no coordinates. This script does NOT fetch or
# reprocess those reads: that needs bowtie2, an 820 MB combined index and ~6 h of
# alignment, none of which the pinned environments provide. Instead the two outputs of
# that pipeline are deposited, so R2 can be verified without it:
#
#   mreseeker_viral_ebv_v2.tar.gz       33 MB -> 172 MB
#       data/viral/ebv_clash/*.tsv            the called sites, per cell line
#       data/viral/ebv_*_{positives,meta,twin,twin_strata}.tsv   the six twin sets
#       data/viral/pred_*_ebv_*.npy           the twin prediction caches
#     Enough for the twin-AUC half of R2 (eval_viral.py), and to rebuild the twin sets
#     with build_windows.py / make_negatives.py.
#
#   mreseeker_viral_ebv_scan_v2.tar.gz  458 MB -> 894 MB
#       data/viral/froc/ebv_{akata,snu719}_min2_utr3/   scan spaces and score arrays
#     Only for the free-response half. Opt in with MRESEEKER_VIRAL_EBV_SCAN=1. Without
#     it, re-deriving those scores costs ~12 h for TargetScanCnn alone (see section 6
#     of src/viral/README.md on --workers).
#
# To regenerate the sites rather than download them, see src/viral/ebv_clash/ and the
# build order in section 5 of src/viral/README.md. Both archives are at Zenodo
# 10.5281/zenodo.25240227 (CC-BY-4.0); set MRESEEKER_VIRAL_EBV_DEPOSIT (and
# MRESEEKER_VIRAL_EBV_SCAN_DEPOSIT) to local copies to skip the downloads.
EBV_DOI="10.5281/zenodo.25240227"
EBV_URL="https://zenodo.org/records/25240227/files/mreseeker_viral_ebv_v2.tar.gz"
EBV_SHA="d79c6d30c589ca1c0182ea76dabac310405907df7ed25b66d640f9321fba95c2"
EBV_SCAN_URL="https://zenodo.org/records/25240227/files/mreseeker_viral_ebv_scan_v2.tar.gz"
EBV_SCAN_SHA="393e08b1862a5b2573bbe504d41aa9e9fbde07b8037e92a0090340037c6b4c11"

# $1 label, $2 url, $3 expected sha256, $4 local override (may be empty), $5 default path
get_deposit() {
  local label="$1" url="$2" want="$3" tar="${4:-$5}" got
  if [[ ! -s "$tar" ]]; then
    echo "-> $label deposit ($EBV_DOI)"
    mkdir -p "$(dirname "$tar")"
    if ! curl -fL --retry 3 --retry-delay 2 --progress-bar -o "$tar.part" "$url?download=1"; then
      rm -f "$tar.part"
      echo "ERROR: could not download the $label deposit from $url" >&2
      exit 1
    fi
    mv "$tar.part" "$tar"
  fi
  got=$(sha256sum "$tar" | cut -d' ' -f1)
  if [[ "$got" != "$want" ]]; then
    echo "ERROR: $label deposit checksum mismatch for $tar" >&2
    echo "  expected $want" >&2
    echo "  got      $got" >&2
    echo "Delete it and re-run, or check the Zenodo record for a newer version." >&2
    exit 1
  fi
  echo "   $label sha256 OK; unpacking into $ROOT/data/"
  tar -xzf "$tar" -C "$ROOT"
}

need_ebv=0
for f in data/viral/ebv_clash/snu719_sites_min2.tsv data/viral/ebv_snu719_min2_twin.tsv \
         data/viral/ebv_akata_min2_twin.tsv data/viral/ebv_snu719host_twin.tsv; do
  [[ -s "$ROOT/$f" ]] || need_ebv=1
done
if [[ "$need_ebv" == 1 ]]; then
  get_deposit "EBV CLASH" "$EBV_URL" "$EBV_SHA" \
    "${MRESEEKER_VIRAL_EBV_DEPOSIT:-}" "$ROOT/data/viral/mreseeker_viral_ebv_v2.tar.gz"
else
  echo "   have the EBV CLASH site and twin sets"
fi

if [[ "${MRESEEKER_VIRAL_EBV_SCAN:-0}" == 1 ]]; then
  need_scan=0
  for f in data/viral/froc/ebv_snu719_min2_utr3/scores_MRESeeker.npy \
           data/viral/froc/ebv_akata_min2_utr3/scores_MRESeeker.npy; do
    [[ -s "$ROOT/$f" ]] || need_scan=1
  done
  if [[ "$need_scan" == 1 ]]; then
    get_deposit "EBV scan" "$EBV_SCAN_URL" "$EBV_SCAN_SHA" \
      "${MRESEEKER_VIRAL_EBV_SCAN_DEPOSIT:-}" \
      "$ROOT/data/viral/mreseeker_viral_ebv_scan_v2.tar.gz"
  else
    echo "   have the EBV scan spaces and score arrays"
  fi
else
  echo "   skipping the EBV scan deposit (458 MB); set MRESEEKER_VIRAL_EBV_SCAN=1 for it"
fi

# --- TarBase v9 bulk export (cross-check, not the source) ---------------------
# The TarBase arm is built by src/viral/fetch_tarbase_viral.py, a two-step crawl of the
# API: interactions, then the experimental setups behind each pair. The bulk export below
# is fetched as an INDEPENDENT CHECK on that crawl, not as its replacement, because it
# cannot replace it:
#   * it is a superset -- restricted to the same 60 miRNA names it carries 24 894 site
#     keys against the crawl's 16 751, and every one of the crawl's keys is present in it
#     (0 crawl-only), so the crawl is a faithful subset but of unexplained extent; and
#   * it lacks the per-setup fields the pipeline filters and strata on -- no `method_type`,
#     `validation`, `year`, `first_author` or `treatment`, and `is_chimeric` is derived
#     from the method, which is what build_windows.py and the host-control pooling use.
# Swapping the arm onto it would change the row population by a third and move R2, so it
# is kept only for the subset check reported in results/viral/README.md.
TB="$ROOT/data/viral/tarbase_bulk"
mkdir -p "$TB"
if [ -s "$TB/Viral_species_TarBase-v9.tsv.gz" ]; then
  echo "   tarbase bulk: $TB/Viral_species_TarBase-v9.tsv.gz"
else
  echo "-> TarBase v9 viral bulk export (cross-check)"
  curl -fsSL --retry 3 -o "$TB/Viral_species_TarBase-v9.tsv.gz.tmp" \
    "https://dianalab.e-ce.uth.gr/tarbasev9/data/Viral_species_TarBase-v9.tsv.gz" \
    && mv "$TB/Viral_species_TarBase-v9.tsv.gz.tmp" "$TB/Viral_species_TarBase-v9.tsv.gz" \
    || { rm -f "$TB/Viral_species_TarBase-v9.tsv.gz.tmp"
         echo "   WARNING: bulk export unreachable; the cross-check is skipped." >&2
         echo "   The TarBase arm itself does not depend on it." >&2; }
fi

# --- re-centred miRBench splits ----------------------------------------------
# Two roles, both load-bearing for published numbers:
#   * make_negatives.py draws the `siteswap` decoy pool from them (the "distinct human
#     AGO2-bound 50-nt windows" it reports), and
#   * eval_viral.py samples CALIB_N rows of manakov_test to set the matched-FPR operating
#     points in results/viral_microt_fpr_sweep.csv.
#
# Asserted, not downloaded, and unlike hg38 this one cannot be fetched from upstream.
# They are **re-centred, ARTIFACT-dropped derivatives** of the miRBench v6 splits, built
# by this project outside src/viral/, and they are NOT the public Zenodo files: against
# AGO2_eCLIP_Manakov2022_test.tsv.gz (Zenodo 14734014) the test split shares only ~177k
# of its 324 171 rows, because the windows were re-centred -- same 50-nt length, different
# sequence. Fetching the Zenodo file here would therefore silently substitute a different
# dataset and move every matched-FPR and siteswap number.
#
# Fetched by the data-deposit block above (Zenodo 10.5281/zenodo.25053508); this
# assertion is the verification step. See "Data availability" in results/viral/README.md.
MB="$ROOT/data/mirbench_orig"
missing=0
for f in manakov_test manakov_leftout; do
  [[ -s "$MB/$f.tsv" ]] || missing=1
done
if [[ "$missing" == 0 ]]; then
  echo "   re-centred miRBench splits: $(wc -l < "$MB/manakov_test.tsv") / $(wc -l < "$MB/manakov_leftout.tsv") lines"
else
  cat >&2 <<MSG
ERROR: missing re-centred miRBench splits in
  $MB
Expected manakov_test.tsv (324 171 rows) and manakov_leftout.tsv (20 054 rows),
four columns: gene, noncodingRNA, noncodingRNA_fam, label.

These are NOT the public miRBench v6 files -- they are this project's re-centred,
ARTIFACT-dropped derivatives, and the public Zenodo copies will NOT reproduce the
published numbers. They ship in the data deposit:

  https://doi.org/10.5281/zenodo.25053508

which the block above downloads automatically; getting here means that failed, the
archive was unpacked somewhere other than the repository root, or this path points at a
checkout that does not have them.

Without them: eval_viral.py cannot build its 'calib' set, so the matched-FPR columns and
results/viral_microt_fpr_sweep.csv are unavailable, and make_negatives.py cannot build
the 'siteswap' arm. The twin arms, the gene-level arm and the FROC arm are unaffected.
MSG
  exit 1
fi

# --- GENCODE annotation -------------------------------------------------------
# Needed to lift the hybrids' transcript coordinates onto hg38 and to find 3'UTRs.
# Asserted rather than downloaded, like the genome: it is already on this machine.
GTF="${GENCODE_GTF:-/mnt/raid1/rafail/aluaca/ref/gencode.v47.primary_assembly.annotation.gtf.gz}"
if [[ -s "$GTF" ]]; then
  echo "   gencode: $GTF"
else
  cat >&2 <<MSG
ERROR: no GENCODE GTF at
  $GTF
Set GENCODE_GTF, or fetch one:
  curl -fL -o gencode.v47.primary_assembly.annotation.gtf.gz \\
    https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_47/gencode.v47.primary_assembly.annotation.gtf.gz
MSG
  exit 1
fi


# --- TargetScan 7 context++ release files --------------------------------------
# For the `TargetScan7ctx_Custom` free-response competitor (src/viral/targetscan_custom.py):
# TargetScan's own Perl, run unmodified. Two archives from targetscan.org, pinned by
# sha256 because targetscan.org serves its *HTML* behind an Anubis proof-of-work wall --
# the data_download page cannot be scraped for the current link, and these two static
# paths are what that page points at for Release 8.0. If a path 404s, the release layout
# moved; the files are small and the pinned hashes identify them exactly.
TS="$ROOT/data/viral/targetscan7"
ts_get () {   # url  sha256  description
  local url="$1" want="$2" what="$3" zip="$TS/$(basename "$1")"
  if [[ ! -s "$zip" ]]; then
    echo "-> targetscan: $what"
    curl -fsSL --retry 3 --retry-delay 2 -o "$zip.tmp" "$url"
    mv "$zip.tmp" "$zip"
  fi
  local got; got=$(sha256sum "$zip" | cut -d' ' -f1)
  [[ "$got" == "$want" ]] || { echo "ERROR: $what sha256 $got != $want" >&2; exit 1; }
}
mkdir -p "$TS"
{
  ts_get "https://www.targetscan.org/vert_80/vert_80_data_download/targetscan_70.zip" \
    6e23c72a920f2a58ecf783fe33a6929bc16bbeb5359b020505c0fc95019bd749 "site-finder script"
  ts_get "https://www.targetscan.org/vert_80/vert_80_data_download/TargetScan7_context_scores.zip" \
    bc79560d5ee389672beffb5332bfc52695c63f6c846c7574bdf21d5b9c95118e "context++ scripts and parameters"
  # Flatten both archives into $TS: targetscan_custom.py copies the five files it needs
  # from there into the arm's work directory, so the layout below is the contract.
  unzip -qo "$TS/targetscan_70.zip" -d "$TS"
  unzip -qoj "$TS/TargetScan7_context_scores.zip" \
    'TargetScan7_context_scores/*' -x 'TargetScan7_context_scores/RNAplfold_in_out/*' -d "$TS"
  for f in targetscan_70.pl targetscan_70_context_scores.pl targetscan_count_8mers.pl \
           TA_SPS_by_seed_region.txt Agarwal_2015_parameters.txt; do
    [[ -s "$TS/$f" ]] || { echo "ERROR: $TS/$f missing after unzip" >&2; exit 1; }
  done
  # All 4^7 seed regions, so TA and SPS are defined for every viral seed -- the reason
  # context++ extends to miRNAs TargetScan has never seen.
  nseed=$(( $(wc -l < "$TS/TA_SPS_by_seed_region.txt") - 1 ))
  [[ "$nseed" -eq 16384 ]] || { echo "ERROR: TA_SPS has $nseed seeds, expected 16384" >&2; exit 1; }
  echo "   targetscan7: scripts + parameters in $TS ($nseed seed regions)"
}

# For the `TargetScanS_Custom` free-response competitor (src/viral/targetscan_conserved.py):
# the conserved-site arm, which is the tool targetscan.org actually serves as "TargetScan
# Custom". It needs two further downloads -- the branch-length/PCT scripts with their
# phylogenies, and TargetScan's 84-species 3'UTR alignment, which is the only large input
# in this repository (795 MB compressed, 7.3 GB on disk). Conservation cannot be computed
# without it: a site is conserved iff the 7mer match is present at the orthologous
# position in enough other vertebrates, which is a statement about the alignment.
#
# Skipped unless MRESEEKER_VIRAL_CONSERVED=1, because every other arm runs without it and
# 7.3 GB is a lot to fetch for one competitor. src/viral/README.md section 3k says what it
# buys.
TSC="$ROOT/data/viral/targetscan_cons"
if [[ "${MRESEEKER_VIRAL_CONSERVED:-0}" == "1" ]]; then
  mkdir -p "$TSC/dl" "$TSC/blpct"
  tsc_get () {   # url  sha256  dest-dir  description
    local url="$1" want="$2" dir="$3" what="$4" zip="$3/$(basename "$1")"
    if [[ ! -s "$zip" ]]; then
      echo "-> targetscan-cons: $what"
      curl -fL --retry 3 --retry-delay 2 --progress-bar -o "$zip.tmp" "$url"
      mv "$zip.tmp" "$zip"
    fi
    local got; got=$(sha256sum "$zip" | cut -d' ' -f1)
    [[ "$got" == "$want" ]] || { echo "ERROR: $what sha256 $got != $want" >&2; exit 1; }
  }
  tsc_get "https://www.targetscan.org/vert_80/vert_80_data_download/targetscan_70_BL_PCT.zip" \
    5ecd0e90c69b42c53d8820ec6cd1d8b8b32f85608fe03c30d567a99669be5885 \
    "$TSC/blpct" "branch-length / PCT scripts and phylogenies"
  tsc_get "https://www.targetscan.org/vert_80/vert_80_data_download/UTR_Sequences.txt.zip" \
    65efe0b468ec6deae87965d7215bf7f39f40faa6069d7f056ca298fd293bce26 \
    "$TSC/dl" "84-species 3'UTR alignment (795 MB)"
  unzip -qoj "$TSC/blpct/targetscan_70_BL_PCT.zip" -d "$TSC/blpct"
  [[ -s "$TSC/dl/UTR_Sequences.txt" ]] || unzip -qoj "$TSC/dl/UTR_Sequences.txt.zip" -d "$TSC/dl"
  for f in blpct/targetscan_70_BL_bins.pl blpct/targetscan_70_BL_PCT.pl \
           blpct/Tree.generic.txt dl/UTR_Sequences.txt; do
    [[ -s "$TSC/$f" ]] || { echo "ERROR: $TSC/$f missing after unzip" >&2; exit 1; }
  done
  # Ten per-bin phylogenies plus the generic one; BL_bins and BL_PCT both die without them.
  ntree=$(ls "$TSC"/blpct/Tree.bin_*.txt 2>/dev/null | wc -l)
  [[ "$ntree" -eq 10 ]] || { echo "ERROR: $ntree bin trees, expected 10" >&2; exit 1; }
  nsp=$(awk -F'\t' 'NR>1{if(!k)k=$1; if($1==k) n++; else {print n; exit}}' "$TSC/dl/UTR_Sequences.txt")
  [[ "$nsp" -eq 84 ]] || { echo "ERROR: alignment has $nsp species rows per gene, expected 84" >&2; exit 1; }
  echo "   targetscan_cons: alignment ($nsp species) + BL/PCT scripts in $TSC"
else
  echo "   targetscan_cons: skipped (set MRESEEKER_VIRAL_CONSERVED=1 for the 7.3 GB alignment)"
fi


echo "OK"
