#!/usr/bin/env bash
# One EBV CLASH library, end to end: SRA -> .hyb.
#
# Intermediates are deleted as soon as the next stage has consumed them. The whole set is
# 600M reads; keeping every FASTQ would be ~165 GB, and /mnt/raid1 is at 96%. Only the
# .hyb file and the cutadapt report survive, which is all hyb_sites.py needs.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
D=/mnt/raid1/rafail/mreseeker_cnn/data/viral/sra_ebv_clash
L="$D/logs"; mkdir -p "$L"            # logs go beside the data, never into the repo
R=/mnt/raid1/rafail/mreseeker_cnn/data/viral/clash_ref
E=/mnt/raid1/rafail/envs/clash/bin
SRR=$1
THREADS=${2:-48}

say() { echo "[$(date +%H:%M:%S)] $SRR: $*"; }

if [[ -s "$D/${SRR}.hyb" ]]; then
  say "already has .hyb ($(wc -l < "$D/${SRR}.hyb") lines) -- skipping"
  exit 0
fi

cd "$D"

if [[ ! -s "${SRR}.sra" ]]; then
  say "downloading"
  curl -sS --retry 5 --retry-delay 5 -C - \
    "https://sra-pub-run-odp.s3.amazonaws.com/sra/${SRR}/${SRR}" -o "${SRR}.sra"
fi
say "downloaded $(du -h "${SRR}.sra" | cut -f1)"

if [[ ! -s "${SRR}.fastq" ]]; then
  say "fasterq-dump"
  "$E/fasterq-dump" --threads 16 --split-spot --skip-technical -O . "${SRR}.sra" \
    > "$L/fqdump_${SRR}.log" 2>&1
fi
rm -f "${SRR}.sra"
say "fastq $(du -h "${SRR}.fastq" | cut -f1)"

say "trim + collapse"
bash "$HERE/trim_collapse.sh" "$SRR" 34 > "$L/trim_${SRR}.log" 2>&1
rm -f "${SRR}.fastq" "${SRR}.trimmed.fq"
say "$(grep -c '^>' "${SRR}.collapsed.fa") unique sequences"

say "bowtie2 + chimera calling"
bash "$HERE/align_call.sh" "$SRR" "$THREADS" > "$L/align_${SRR}.log" 2>&1
rm -f "${SRR}.collapsed.fa"
say "DONE: $(wc -l < "${SRR}.hyb") chimeras"
grep -E "^chimeras" "$L/chimera_${SRR}.log" || true
