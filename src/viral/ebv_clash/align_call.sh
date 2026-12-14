#!/usr/bin/env bash
# bowtie2 (the paper's exact parameters) piped straight into the chimera caller.
#
# The SAM is never written to disk: with -k 20 over millions of reads it would be hundreds
# of GB, and nothing downstream needs it. The caller consumes the stream and writes only
# the .hyb lines.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
D=/mnt/raid1/rafail/mreseeker_cnn/data/viral/sra_ebv_clash
L="$D/logs"; mkdir -p "$L"            # logs go beside the data, never into the repo
R=/mnt/raid1/rafail/mreseeker_cnn/data/viral/clash_ref
E=/mnt/raid1/rafail/envs/clash/bin
SRR=${1:-SRR11351370}
THREADS=${2:-48}

"$E/bowtie2" -p "$THREADS" -f -x "$R/clash_idx" -U "$D/${SRR}.collapsed.fa" \
  --local -D 20 -R 3 -N 0 -L 16 -k 20 -i S,1,0.50 --score-min L,18,0 \
  --ma 1 --np 0 --mp 2,2 --rdg 5,1 --rfg 5,1 --no-unal --reorder \
  2> "$L/bt2_${SRR}.log" \
  | python3 -I "$HERE/call_chimeras.py" --biotypes "$R/enst_biotype.tsv" \
      --out "$D/${SRR}.hyb" 2> "$L/chimera_${SRR}.log"

echo "=== bowtie2"; tail -6 "$L/bt2_${SRR}.log"
echo "=== chimeras"; cat "$L/chimera_${SRR}.log"
echo "=== .hyb"; wc -l < "$D/${SRR}.hyb" | sed 's/^/lines: /'
head -2 "$D/${SRR}.hyb"
