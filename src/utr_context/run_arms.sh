#!/usr/bin/env bash
# 3'UTR context arms. All arms train on the SAME rows: only those whose 50-nt window centre was
# placed in a MANE/canonical 3'UTR by src/utr_context/build_utr.py (35% of Manakov train), so the
# comparison is apples-to-apples and every arm is a 3'UTR model.
#
#   base150  current architecture, 150-nt input, global pool          <- the reference
#   ctxN     1050-nt input, anchored readout, no context branch       <- is it the length, or the context?
#   ctxK     + content-free learned distance weighting w(d)           <- is content-dependence needed?
#   ctxA     + query-dependent attention with learned bias b(d)       <- the full branch
#   ctxShuf  ctxA with ALL context shuffled per row                    <- confounded: also scrambles the
#                                                                        ~+/-120 nt the receptive field reads
#   ctxShuf2 ctxK with context shuffled only beyond +/-120 nt          <- clean content control
#   ctxFar   ctxK reading only context beyond +/-120 nt                <- is it context, or a second look
#                                                                        at the window? THE gate for shipping
#
# Arms differ in MRESEEKER_MRE_LEN, which is an import-time constant, so each runs as its own
# process. Arms sharing an input table are run in SEQUENCE: the tokenisation cache
# (*.cnncache.npz) lives next to the table and parallel arms would race writing it.
#
#   PROBE=1 bash src/utr_context/run_arms.sh          # 1 epoch of ctxA, to time it
#   SEEDS="42 43 44" nohup bash src/utr_context/run_arms.sh > data/utr_context/arms/run.log 2>&1 &
set -euo pipefail
cd /mnt/raid1/rafail/mreseeker
export PYTHONUNBUFFERED=1
PX="pixi run --frozen --manifest-path dependencies/cnn/pixi.toml"
ARCH="--seq-pairing embed --pair-embed-dim 16 --seq-pool gem --seq-filters 64 --seq-dim 128 \
      --n-conv-blocks 6 --n-pool-blocks 4 --block-pool max --ema"
COLS="--mre-col gene_ctx --mirna-col noncodingRNA --family-col noncodingRNA_fam"
D=data/utr_context
EPOCHS=${EPOCHS:-30}
BATCH=${BATCH:-256}
SEEDS=${SEEDS:-"42 43 44"}
ARMS=${ARMS:-"base150 ctxN ctxK ctxA ctxShuf"}
# Context input length in nt (50-nt window + 2*half). 550 = +/-250 nt: the cumulative distance
# curve (results/utr_context/distance_cumulative.tsv) puts ~2/3 of the attainable gain inside
# d=250, at half the compute of +/-500 — 10.4 vs 19.2 min/epoch over 796k rows on an A5000.
CTXLEN=${CTXLEN:-550}

# arm -> input length, table dir, extra model flags
len_of()  { case $1 in base50) echo 50;; base150) echo 150;; *) echo "$CTXLEN";; esac; }
dir_of()  { case $1 in base50) echo "$D/ctx50";; base150) echo "$D/ctx150";; ctxShuf) echo "$D/ctx${CTXLEN}_shuf";; ctxShuf2) echo "$D/ctx${CTXLEN}_shufkeep120";; *) echo "$D/ctx${CTXLEN}";; esac; }
flag_of() {
  case $1 in
    base50|base150) echo "--readout global";;
    ctxN)    echo "--readout anchored --win-len 50 --ctx-mode none";;
    ctxK|ctxShuf2) echo "--readout anchored --win-len 50 --ctx-mode kernel --ctx-heads 4";;
    ctxFar)  echo "--readout anchored --win-len 50 --ctx-mode kernel --ctx-heads 4 --ctx-min-d 120";;
    *)       echo "--readout anchored --win-len 50 --ctx-mode attn   --ctx-heads 4";;
  esac
}

train_one() {       # arm seed epochs out
    local arm=$1 seed=$2 ep=$3 out=$4
    local L; L=$(len_of "$arm"); local T; T=$(dir_of "$arm")
    mkdir -p "$(dirname "$out")"
    echo "######## $arm seed $seed  MRE_LEN=$L  table $T  $(date)"
    MRESEEKER_MRE_LEN=$L $PX python3 src/training/cnn/cnn_branches_mreseeker.py train \
        --train "$T/manakov_train_nochr2.tsv.gz" --val "$T/manakov_val_chr2.tsv.gz" \
        $COLS --epochs "$ep" --batch-size "$BATCH" --lr 1e-3 $ARCH $(flag_of "$arm") \
        --balance --seed "$seed" --out "$out" 2>&1
}

if [ "${PROBE:-0}" = "1" ]; then
    echo "== timing probe: 1 epoch of ctxA (includes building the tokenisation cache) =="
    ARM=${PROBE_ARM:-ctxA}
    T0=$SECONDS
    train_one "$ARM" 42 1 "$D/arms/probe/$ARM.pt"
    echo "== probe $ARM: $((SECONDS-T0))s wall for 1 epoch incl. cache build and validation"
    exit 0
fi

for SEED in $SEEDS; do
    for ARM in $ARMS; do
        O=$D/arms/$ARM/s$SEED/cnn.pt
        [ -s "$O" ] && { echo "skip $ARM s$SEED (exists)"; continue; }
        mkdir -p "$D/arms/$ARM"          # the log redirect below is expanded before train_one runs
        train_one "$ARM" "$SEED" "$EPOCHS" "$O" > "$D/arms/$ARM/s$SEED.log" 2>&1 || \
            echo "!! $ARM s$SEED failed, see $D/arms/$ARM/s$SEED.log"
    done
done
echo "== done $(date)"
