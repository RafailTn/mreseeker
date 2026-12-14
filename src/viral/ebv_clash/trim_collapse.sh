#!/usr/bin/env bash
# Trim the miRCat-33 3' linker and collapse identical reads, hyb style.
#
# The linker is the one the paper names: 5'-TGGAATTCTCGGGTGCCAAGG-3'. Reads that never
# reached the adapter are kept too (a 100-nt read can hold both halves without read-
# through), so this is -m/length filtering, not --discard-untrimmed.
#
# Collapsing is what gives each entry its read-support weight: hyb writes the count as the
# id suffix ("6008_59" = 59 identical reads), and hyb_sites.py reads it back from there.
set -euo pipefail
D=/mnt/raid1/rafail/mreseeker_cnn/data/viral/sra_ebv_clash
SRR=${1:-SRR11351370}
MINLEN=${2:-34}        # two halves of >=17; the paper's --score-min L,18,0 is similar

cutadapt -j 32 -a TGGAATTCTCGGGTGCCAAGG -m "$MINLEN" -O 6 \
         -o "$D/${SRR}.trimmed.fq" "$D/${SRR}.fastq" > "$D/${SRR}.cutadapt.txt"

# Collapse on sequence. 40M reads fit in a hash on this box (376 GB RAM), which is far
# faster than sorting 11 GB. Output is FASTA named <serial>_<count>.
awk 'NR%4==2 {c[$0]++} END {i=0; for (s in c) {i++; print ">" i "_" c[s] "\n" s}}' \
    "$D/${SRR}.trimmed.fq" > "$D/${SRR}.collapsed.fa"

echo "--- $SRR"
grep -c "^>" "$D/${SRR}.collapsed.fa" | sed 's/^/unique sequences: /'
awk '/^>/{split($0,a,"_"); n+=a[2]} END{print "reads retained:  " n}' \
    "$D/${SRR}.collapsed.fa"
grep -E "Reads with adapters|Reads written|Total reads processed" "$D/${SRR}.cutadapt.txt"
