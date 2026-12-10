# Whole-3'UTR context around the 50-nt MRE window

Question: should the CNN see the whole 3'UTR while the label stays about the central 50 nt? Before changing the
architecture, this folder checks cheaply whether anything outside the window carries signal the base models miss.
No CNN, GPU or retraining: it uses existing scores (N2X 50-nt, 3 seeds; base 150-nt `p150`) plus hand-built UTR
features.

**Why miRNA-specific features matter.** miRBench twin negatives reuse the positive's window, so a positive and its
twin share the same UTR. miRNA-independent context (UTR length, AU content, position in the UTR) is identical within
a twin pair. Only miRNA-specific context can move the twin-paired AUC: other sites of the same miRNA, or
cooperative spacing. The control-miRNA arm (`cAll`: same features, for a different-family miRNA with the same seed
G+C) separates real pairing from a UTR-composition prior.

| script | does | writes |
|---|---|---|
| `build_utr.py` | one 3'UTR per protein-coding gene (GENCODE v47, MANE Select, else Ensembl canonical); places each row's window in it | `data/utr_context/utr3.tsv.gz`, `map/<set>.tsv.gz` |
| `features.py` | seed sites of the row's miRNA (and of a control miRNA) outside the window, in distance rings; miRNA-independent UTR features | `data/utr_context/feat/<set>.tsv.gz` |
| `evaluate.py` | boosted model on manakov_val_chr2: base logit + one feature group; held-out deltas with bootstrap CIs over UTRs; Expt8 occupancy | `results/utr_context/{eval,deltas,occupancy,feature_twin_auc}.tsv` |
| `distance_profile.py` | how far does usable context reach? Per-ring twin AUC, then cumulative arms out to distance D, to pick the context length L | `results/utr_context/distance_{rings,cumulative}.tsv` |
| `cluster_check.py` | is the far-site gain sequence-driven or only detection-driven? Splits far sites into those overlapping another detected positive of the same (UTR, miRNA) and those overlapping nothing | `results/utr_context/cluster_check_{counts,deltas}.tsv` |

`common.py` holds paths, the set list and the seed-site finder.

## Run

From the repo root, in the cnn env (about 4 min in all on 32 cores):

```bash
PX="pixi run --manifest-path dependencies/cnn/pixi.toml"
$PX python3 src/utr_context/build_utr.py
$PX python3 src/utr_context/features.py
$PX python3 src/utr_context/evaluate.py
$PX python3 src/utr_context/cluster_check.py
$PX python3 src/utr_context/distance_profile.py
```

Inputs:
- `data/seedless/strata/<set>.tsv.gz`: row-aligned with the N2X predictions; carries `p150`.
- `data/recentre50/arms/N2X/s4{2,3,4}/pred_<set>.npy`.
- `data/relabel/noise/eval_win_v2/50/occupancy.tsv`.
- GENCODE v47 and the GRCh38 genome. Override the paths with `GENCODE_GTF` and `GRCH38_FA`.

## Reading the arms

`U` (UTR length, position, AU) is identical within a twin pair, so it is the null arm; `cAll` / `cBC_unsup`
repeat the site features for a control miRNA (other family, same seed G+C), so a gain there means a
UTR-composition prior rather than pairing. Only the twin-paired AUC isolates miRNA-specific signal.

`cluster_check.py` exists because nearby binding can genuinely make a site easier to bind: a far site that
coincides with another detected chimera is not an artifact by itself. The usable question is whether far sites
help when *nothing was detected there* (`mBC_unsup`, and the `solo` stratum, where supported sites cannot
exist). That part is predictable from sequence alone; a gain confined to `mBC_sup` would instead track where
this dataset found chimeras, which coverage and expression also drive.

`distance_profile.py` sets the input length: a model reading centre +/- L sees sites out to about d = L - 25
from the window edge, so the D at which the held-out gain stops rising gives **L ~ D + 25**.

## Results

Rows placed in a 3'UTR: 27-50% per set, ~98% sequence-matched. 19,266 genes, median 3'UTR 1,064 nt.
(v1 of `evaluate.py`, before the `logmin7_BC` fix and the 150-nt occupancy base, is kept in
`results/utr_context/v1/`.)

### 1. Far sites add over the 150-nt base, and the effect is miRNA-specific

`evaluate.py`, arms over `p150`, 6 large sets. `U` (miRNA-independent) and `cAll` (control miRNA) are
**negative on every set**; `mA` (sites 1-50 nt out) is ~0, as it must be for a base that already sees them.

| set | `mBC` auPRC | `mBC` twin AUC |
|---|---|---|
| manakov_test | +0.0043 [+0.0035,+0.0051] | +0.0112 [+0.0084,+0.0137] |
| manakov_leftout | +0.0031 [+0.0012,+0.0051] | +0.0018 [-0.0046,+0.0077] |
| gse304955 | +0.0084 [+0.0071,+0.0098] | +0.0175 [+0.0146,+0.0211] |
| gse263552 | +0.0099 [+0.0088,+0.0110] | +0.0176 [+0.0142,+0.0210] |
| gse180129_HSPC | +0.0016 [+0.0010,+0.0022] | +0.0058 [+0.0031,+0.0085] |
| gse180129_Kasumi1 | +0.0067 [+0.0056,+0.0080] | +0.0190 [+0.0129,+0.0243] |

Expt8 occupancy (label-free) over the 150-nt base: within-miRNA rho 0.390 -> 0.424, **+0.034
[+0.027,+0.039]**; control miRNA -0.006. Over N2X the same arm gives +0.038 (N2X base 0.235).

### 2. The far-site signal is sequence-driven everywhere, but only adds over the base off-Manakov

`cluster_check.py`. A far site is **supported** if another row of the same (3'UTR, miRNA) is a labelled
positive there. Two readouts, because they answer different questions:

- `raw_*` = twin AUC of the bare count. Does the feature carry miRNA-specific signal at all? No fit involved,
  so no fit can distort it.
- arm deltas = does it add *beyond the 150-nt base*? Each stratum is fit on rows of its own kind.

| set | raw_sup (all) | raw_unsup (all) | raw_unsup (solo) | `mBC_unsup` solo gain |
|---|---|---|---|---|
| manakov_test | 0.5198 | 0.5070 | 0.5222 | -0.0038 [-0.0079,+0.0003] |
| manakov_leftout | 0.5043 | 0.5188 | 0.5284 | -0.0045 [-0.0108,+0.0017] |
| gse304955 | 0.5134 | 0.5470 | 0.5441 | **+0.0063** [+0.0022,+0.0101] |
| gse263552 | 0.5118 | 0.5443 | 0.5405 | **+0.0055** [+0.0016,+0.0094] |
| gse180129_HSPC | 0.5070 | 0.5190 | 0.5304 | +0.0006 [-0.0029,+0.0039] |
| gse180129_Kasumi1 | 0.5105 | 0.5323 | 0.5405 | +0.0076 [-0.0000,+0.0142] |

- **Unsupported far sites carry miRNA-specific signal on every set**, solo rows included (0.522-0.544), and on
  5 of 6 sets they carry *more* than supported ones. The signal is not an artifact of clustered detection.
- **It adds over the 150-nt base only on the independent sets** (+0.0055..+0.0076 solo). On Manakov it adds
  nothing, which fits the base having been trained there: headroom appears where it generalises less well.
- Control miRNA (`cBC_unsup`) negative throughout.
- In the `all` stratum `mBC` reaches +0.008..+0.012 twin AUC, but on manakov_test that is almost entirely
  `mBC_sup` (+0.0110): supported counts are **label-informed** (a site counts as supported only because a
  neighbour is labelled positive), so `mBC_sup` is a diagnostic of clustering, never a usable model.
  `mBC_unsup` is biased the other way, so a positive result there is conservative.

A superseded first pass (models fit on the whole population, carrying the wrong sign into solo rows and
reporting a spurious null there) is kept in `results/utr_context/v1_clustercheck/`.

### 3. How far context reaches: L ~ 500, with +/-275 the cheap option

`distance_profile.py`. Per-ring twin AUC of 7mer+ counts on the fit set, miRNA-specific gap = row - control.
Rings differ in width, so the per-nt column is what decays:

| d from window edge | gap | gap per 1000 nt |
|---|---|---|
| 1-10 | 0.0158 | 1.58 |
| 11-20 | 0.0083 | 0.83 |
| 21-40 | 0.0092 | 0.46 |
| 41-50 | 0.0027 | 0.27 |
| 51-100 | 0.0086 | 0.17 |
| 101-150 | 0.0036 | 0.07 |
| 151-250 | 0.0019 | 0.02 |
| 251-500 | 0.0074 | 0.03 |
| 501-1000 | -0.0010 | 0.00 |
| >1000 | -0.0035 | 0.00 |

Density of signal falls steeply, but distant nucleotides are many, so the **cumulative** gain keeps rising.
Twin AUC delta by cut D (input length L ~ D + 25):

| set | D=50 | 100 | 150 | 250 | 500 | 1000 | all |
|---|---|---|---|---|---|---|---|
| manakov_test | -0.0012 | 0.0027 | 0.0058 | 0.0079 | 0.0111 | 0.0118 | 0.0116 |
| manakov_leftout | 0.0011 | 0.0030 | 0.0039 | 0.0039 | 0.0049 | 0.0044 | 0.0004 |
| gse304955 | -0.0012 | 0.0035 | 0.0062 | 0.0104 | 0.0137 | 0.0155 | 0.0159 |
| gse263552 | -0.0007 | 0.0054 | 0.0075 | 0.0119 | 0.0150 | 0.0162 | 0.0146 |
| gse180129_HSPC | 0.0003 | 0.0049 | 0.0059 | 0.0071 | 0.0054 | 0.0046 | 0.0051 |
| gse180129_Kasumi1 | -0.0001 | 0.0092 | 0.0117 | 0.0170 | 0.0201 | 0.0204 | 0.0206 |

- **D=50 is ~0 everywhere**: the 150-nt base already exploits +/-50 nt. Sanity check passed.
- **D=500 captures ~90%** of the attainable gain; D=1000 adds <=0.002 and goes the wrong way on HSPC, so
  treat >500 nt as noise. **D=250 (+/-275 nt) captures ~2/3** at about half the input length.
- No long-sequence machinery is implied: the useful range is a few hundred nt, and the single-query
  attention readout reaches it in one hop.

### What this does and does not bound

**Lower bound, not an estimate of the ceiling.** These features count canonical sites, so they capture only
*which* sites exist. A twin pair shares the window and the whole surrounding sequence, so the only thing that
can differ between a positive and its twin negative is the miRNA - and it differs in two ways: which positions
pair, and **how the same positions are weighted** (the attention query comes from the miRNA-specific centre,
so identical context is weighted differently for two miRNAs). Hand counts can express the first and not the
second, so the measured +0.005..+0.008 is a floor for a learned context branch. The `ctxA` vs `ctxK` ablation
in the plan measures exactly that second mechanism.

**The twin design is good training signal here.** The same context appears twice with two different miRNAs and
opposite labels, so a context branch cannot learn a location prior (UTR identity, length, AU, accessibility
are all held constant within the pair). It must learn miRNA-specific weighting or contribute nothing.

**Where the gain is expected.** Nothing over the base on Manakov, +0.005..+0.008 twin AUC on independent cell
types. If the aim is better generalisation off the training distribution, that is the relevant column; if the
aim is a better Manakov number, this analysis does not support it.

**Still untested:** non-canonical context (the stated motivation), whether a learned branch beats these counts,
and family-grouped fit/test splits - the fit/test split here is by chromosome, so 3'UTRs never leak but miRNA
families appear in both. Only rows in a MANE/canonical 3'UTR (27-50% per set) are covered.

## Wave 1 (seed 42, +/-250 nt context, 3'UTR rows only)

All three arms: same 796,059 train / 68,615 chr2 val rows, same ARCH, patience 10.
`base150` early-stopped at 20 (best 14); `ctxN` converged by ~19 (flat 0.9310->0.9312 to epoch 30);
`ctxA` plateaued by epoch 12 and was stopped at 18 (best val auPRC 0.9344) when per-epoch gains fell
to ~1e-5 — stopping early can only understate it, and it was already the leading arm.

Val auPRC (chr2, NOT held out: it drove early stopping for every arm):
base150 0.9282 -> ctxN 0.9312 (+0.0030, anchoring) -> ctxA 0.9344 (+0.0031, context branch).

Twin-paired AUC (the metric that isolates miRNA-specific signal: a twin pair shares the window
*and* the whole context), 95% CI over 3'UTRs:

| set               | base150 | ctxN   | ctxA   | ctxA-base150          | ctxA-ctxN |
|-------------------|---------|--------|--------|-----------------------|-----------|
| gse304955         | 0.7570  | 0.7607 | 0.7711 | +0.0140 [.0103,.0181] | +0.0104   |
| gse263552         | 0.7278  | 0.7325 | 0.7424 | +0.0146 [.0112,.0177] | +0.0099   |
| gse180129_Kasumi1 | 0.7204  | 0.7239 | 0.7360 | +0.0156 [.0090,.0234] | +0.0121   |
| gse180129_HSPC    | 0.8009  | 0.8035 | 0.8074 | +0.0065 [.0021,.0099] | +0.0039   |
| manakov_test      | 0.8296  | 0.8353 | 0.8427 | +0.0130 [.0104,.0157] | +0.0074   |
| manakov_leftout   | 0.8723  | 0.8745 | 0.8782 | +0.0059 [-.0009,.0136]| +0.0037   |

hejret_test (218 pairs) and klimentova_test (148, CI undefined — too few 3'UTR groups) are too small
to read; they are in arms_eval.tsv for completeness only.

`ctxA-ctxN` is positive on every set, so the gain is not the near flank: `ctxN` already sees ~+/-120 nt
through the conv receptive field (measured: zero logit change at 120 nt, non-zero at 56). It is 2-3x
the ~+0.005 the hand-feature test predicted, as expected — that test counted canonical sites only and
could not express miRNA-dependent weighting of identical context.

b(d) (results/utr_context/arms_bias_ctxA_s42.tsv): all four heads decay monotonically from the nearest
column, with NO 8-40 nt cooperativity peak; they differ in sharpness (head1 spans -8.6..-1.4, head3
-0.58..-0.06, i.e. near-uniform). Every head prefers 3' over 5' context at equal |d| — but the 5' side
is N-padded more often (18.4% vs 15.3% of rows), which is the mundane explanation to rule out first.
b(d) is only the distance prior: attention is softmax(q.k/sqrt(d) + b(d)), so a monotone b(d) does not
show content-dependence is unnecessary. `ctxK` is what tests that.

### Known geometry imprecisions (equal across arms, so comparisons hold)

- The anchor is 4 feature columns covering nt [240,304) = **64 nt**, not 50: the stride is 16 nt and
  50 is not a multiple of it. Fix without changing stride = weight each column by its overlap with
  [250,300) (6/16, 1, 1, 12/16 -> exactly 50 nt).
- Floor pooling drops the input tail: 550 -> 34 cols = 544 nt, so the last 6 nt are never seen (150-nt
  input loses 6, the 300-nt checkpoint loses 12). Not a misalignment — the readout's `L//16` matches the
  real conv width at every length tested.
- Both fixes need a retrain, and both are parameter-free, so old checkpoints would load with NO error
  and score differently. Gate any fix behind a `model_args` key whose `setdefault` is the old
  behaviour. Do them together, picking a 16-aligned length (544 = half 247) so nothing is dropped.

## Wave 2 (seed 42): the controls change the conclusion

| set               | base150 | ctxN   | ctxK   | ctxA   | ctxShuf | ctxA-ctxK | ctxK-ctxN |
|-------------------|---------|--------|--------|--------|---------|-----------|-----------|
| gse304955         | 0.7570  | 0.7607 | 0.7716 | 0.7711 | 0.7459  | -0.0005   | +0.0109   |
| gse263552         | 0.7278  | 0.7325 | 0.7433 | 0.7424 | 0.7013  | -0.0009   | +0.0108   |
| gse180129_Kasumi1 | 0.7204  | 0.7239 | 0.7362 | 0.7360 | 0.6942  | -0.0002   | +0.0123   |
| gse180129_HSPC    | 0.8009  | 0.8035 | 0.8108 | 0.8074 | 0.7717  | -0.0034   | +0.0073   |
| manakov_test      | 0.8296  | 0.8353 | 0.8428 | 0.8427 | 0.7800  | -0.0001   | +0.0075   |
| manakov_leftout   | 0.8723  | 0.8745 | 0.8734 | 0.8782 | 0.8308  | +0.0048   | -0.0011   |

Twin AUC. Val auPRC: ctxK 0.9346 vs ctxA 0.9344 vs ctxShuf 0.8979.

**1. Distant context helps.** ctxK-base150 = +0.0099..+0.0158 on the independent sets, every CI excluding
zero; ctxK-ctxN = +0.007..+0.012, so it is signal from beyond the ~+/-120 nt conv receptive field.

**2. The attention adds nothing.** ctxA-ctxK is ~0 or slightly negative on all four independent sets and
on manakov_test. A content-free learned distance kernel — no query, no keys, the same weighting for every
miRNA — captures the whole gain, consistent with b(d) learning only a monotone decay. So the model is NOT
exploiting miRNA-specific weighting of shared context; prefer ctxK (simpler, no q/k/v) over ctxA.

**3. ctxShuf collapses** (-0.011..-0.050 vs base150), so context *content* matters — but this control is
CONFOUNDED: it scrambles the +/-120 nt the receptive field reads in every arm, so the loss cannot be
attributed to the context branch. A clean version (ctxShuf2) must shuffle only beyond +/-120 nt.

**Budget confound, mine:** ctxA s42 was stopped manually at epoch 18 (gains ~1e-5/epoch) while ctxK ran to
natural early stopping at 40 (best ~30) — 18 vs 30 epochs, favouring ctxK in exactly the comparison above.
ctxA's last six epochs moved +1e-4, so this probably does not close a 0.000..0.003 gap, but it is being
re-run to natural stopping; the epoch-18 run and its predictions are kept in arms/ctxA/s42_ep18_manualstop/.

## Final: three seeds (42/43/44), seed-averaged probabilities

Val auPRC per seed — base150 0.9282/0.9282/0.9282 (zero spread), ctxK 0.9346/0.9343/0.9347,
ctxA 0.9344/0.9346/0.9346. ctxN and ctxShuf: seed 42 only.

Twin AUC on seed-mean probability, 95% CI over 3'UTRs:

| set               | base150 | ctxN   | ctxK   | ctxA   | ctxShuf | ctxK-base150          | ctxA-ctxK |
|-------------------|---------|--------|--------|--------|---------|-----------------------|-----------|
| gse180129_Kasumi1 | 0.7188  | 0.7239 | 0.7387 | 0.7393 | 0.6942  | +0.0198 [.0131,.0260] | +0.0007   |
| gse263552         | 0.7308  | 0.7325 | 0.7466 | 0.7459 | 0.7013  | +0.0158 [.0123,.0190] | -0.0006   |
| gse304955         | 0.7600  | 0.7607 | 0.7726 | 0.7722 | 0.7459  | +0.0126 [.0094,.0159] | -0.0004   |
| manakov_test      | 0.8336  | 0.8353 | 0.8456 | 0.8449 | 0.7800  | +0.0120 [.0094,.0143] | -0.0006   |
| gse180129_HSPC    | 0.8022  | 0.8035 | 0.8131 | 0.8153 | 0.7717  | +0.0110 [.0073,.0136] | +0.0022   |
| manakov_leftout   | 0.8732  | 0.8745 | 0.8789 | 0.8813 | 0.8308  | +0.0057 [-.0005,.0130]| +0.0024   |

auPRC moves the same way: ctxK-base150 = +0.0053..+0.0123, every CI excluding zero.
hejret_test (218 pairs, -0.0092 [-.0335,+.0177]) and klimentova_test (148, CI undefined) stay unreadable.

**Settled.** (1) Context is worth +0.011..+0.020 twin AUC over the 150-nt global-pool baseline on the
four independent sets, replicated over three seeds against a baseline with ZERO seed spread.
(2) ctxA-ctxK = -0.0006..+0.0024: the attention is a tie with the content-free distance kernel over
three seeds, with the sign flipping between sets and seeds. Ship ctxK, not ctxA.

**How ctxK reads context** (results/utr_context/arms_bias_ctxA_s42.tsv and the fixed ctxK softmax):
34 feature columns of 16 nt; 4 overlap the window (nt 240-304) and are read at high resolution
(masked mean + max -> 128 dims); the other 30 (d=5..235 nt) are compressed to ONE 64-dim
distance-weighted average. Both feed a 192 -> 1 head, so context does enter the prediction — what is
anchored is the resolution (~2 dims/nt for the window vs ~0.13 dims/nt for the context), not the
information. ctxK's weights are fixed (no query), and the heads specialised by scale: head0 puts
98.8% of its weight within 60 nt, head3 only 21.9% (55.3% beyond 120 nt). ctxK still moves twin AUC
because the WEIGHTS are miRNA-independent while the VALUES are not — each column is that miRNA's
best pairing against that 16-nt stretch.

### Still open (deliberately not run)

- **ctxFar** (`--ctx-min-d 120`, code in place, verified): the nearest context column starts 5 nt out
  and its receptive field overlaps the labelled window, so part of the gain could be a second look at
  the window rather than distant context. THE gate before shipping.
- **ctxShuf2** (`ctx550_shufkeep120/`, tables built): clean content control.
- **base50** (`ctx50/`, tables built): the shipped 50-nt geometry on these rows. base150 is NOT the
  production model, so the gain over what is actually deployed is still unmeasured.
- **ctxN at 3 seeds**: ctxN is one seed AND the only budget-truncated run (best at epoch 29 of 30),
  so ctxK-ctxN (+0.0096..+0.0148) is the least-supported number here. ~8 h/seed.
