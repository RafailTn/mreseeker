# Does MRESeeker generalise to human targets of viral miRNAs?

MRESeeker is a CNN trained only on **human** AGO2 chimeric eCLIP/CLASH data. A virally
encoded miRNA is an out-of-distribution 22-mer, so predicting its human targets is a strict
generalisation test: the model cannot rely on miRNA identity, and — as shown below — largely
cannot rely on the seed either.

This folder reports that test. Procedures are summarised here and specified in
[`src/viral/README.md`](../../src/viral/README.md).

## Summary

1. **The model generalises to viral miRNAs.** On KSHV chimeric reads it reaches twin AUC
   **0.815** (95% CI 0.807–0.822), against 0.674 for TargetScanCnn, 0.555 for a 7mer seed
   rule and 0.493 for random.
2. **There is no viral penalty.** Human miRNAs from the *same libraries, cells and protocol*
   score **0.776** — below the viral miRNAs — so the result is not explained by viral sites
   being easier.
3. **The signal is not seed recall.** Seed-free sites reach 0.779 and miRNAs whose seed is
   absent from training reach 0.811. 20 of 22 KSHV miRNAs are seed-novel to the model.
4. **Published viral MRE coordinates are unreliable, and this changes the conclusion.**
   TarBase v9 and the primary reads describe the same experiment and agree on 86.3% of
   (miRNA, gene) pairs, but only **6.8%** of TarBase's MREs lie within 50 nt of a chimeric
   footprint — only **5.3×** above a within-gene random null, against 61× for TarBase's
   PAR-CLIP viral imports and 18× for microT-CNN's re-analysis. The cause is identifiable
   and internal to that export: 86.7% of those rows are labelled CDS while falling in an
   intron, and 95.4% lie within one spliced-transcript length of the gene's 5′ end — the
   signature of transcript-relative offsets written as genomic coordinates. Scored on
   TarBase's coordinates the same model reads 0.526; on read-anchored coordinates, 0.815.
5. **The lead survives the harder task.** Scanning whole 3'UTRs — 5.98 M (window, miRNA)
   slots, every non-site window competing — MRESeeker leads at every matched false-call
   budget, recovering **195 sites at 44.0% precision** where TargetScanCnn recovers 27 at
   9.6%. TargetScanCnn does not beat a 6mer baseline on this task; MRESeeker does, by
   1.7–3×. Recall in free response is far below twin AUC for every model, and the size of
   that gap is the point.
6. **Recall-only evaluation cannot support model claims.** On the one prior published
   evaluation of any model on this task, a uniform-random predictor exceeds the reported
   recall at both published thresholds — a property of the metric, not of that model.

## Data

Five sources, all experimental; none derived from a target-prediction tool, which would make
the benchmark circular. Provenance and processing: [`src/viral/README.md`](../../src/viral/README.md).

| source | evidence | scope | used as |
| --- | --- | --- | --- |
| GSE101978 `.hyb` (Gay 2018, PMID 29386283) | qCLASH chimeric reads | KSHV, TIVE-LTC | **primary** site set + host control + knockout control |
| TarBase v9 | curated MREs | EBV + KSHV | secondary site set (coordinate-level; see §R2) |
| microT-CNN suppl. `Figure4` (PMC11685103) | the 2 789 sites of the only prior evaluation | EBV + KSHV | like-for-like comparison |
| Ungerleider 2021 suppl. (PMID 33956915) | (miRNA, gene) pairs, no coordinates | EBV + KSHV | gene-level arm |
| Manakov AGO2 eCLIP | human sites | human | threshold calibration, held out |

## Methods

**Task.** Each positive is a 50-nt hg38 window centred on an experimentally determined MRE,
paired with the miRNA observed binding it. All five sources are converted to one schema and
passed through one window cutter, so differences between sets reflect the evidence, not the
pipeline.

**Negatives (twin design).** The negative for each positive is *the same window* re-paired
with a different viral miRNA never observed binding that gene. Within a pair every
site-only property — accessibility, conservation, region, GC, mappability, source study,
window construction — is held constant, so only miRNA-specific signal can separate them.
Decoys are drawn **frequency-matched**: the negative class contains the same multiset of
miRNAs as the positive class, permuted across windows, which prevents a model from scoring
well by learning which miRNAs are common. Sampling is deterministic
(`seed = sha256(miRNA name)`), and every shipped twin set rebuilds **byte-identically**
from its positives and metadata — verified for all six. Measured on the shipped sets,
windows are shared within pair 100.00%, miRNA-share drift is 0.00000, and both classes
carry identical miRNA repertoires.

**Metric.** `twin_auc` is the paired statistic
`mean[(s_pos > s_neg) + 0.5·(s_pos = s_neg)]` over pairs — the probability a positive
outscores *its own* twin. Chance is 0.5. Significance is the exact binomial test `twin_p`,
which is the quoted test; the reported interval is a 2 000-draw percentile bootstrap over
pairs, which describes the spread of a score vector rather than testing against chance.

The chance floor is read **across** sets, not from any single random draw. The uniform-random
arm lands at 0.490–0.501 on seven of the eight sets, but on `host_twin` — the smallest, at
1 409 pairs — one fixed seed happens to reach 0.535 (CI [0.508, 0.561], p = 0.009). Both the
interval and the exact test flag that draw, correctly: it is a real 1-in-100 fluctuation of
*that* seed, not a property of the design. It is reported rather than reseeded away, and it
is the reason no conclusion here rests on a single set's random arm.

**Comparators.** TargetScanCnn (McGeary 2019), a canonical 7mer seed rule, and a
uniform-random predictor, all run through miRBench on identical windows.

## Results

### R1 — Primary: KSHV chimeric reads

Twin AUC on `kshv_hyb_min2_twin` (sites with ≥2 chimeric reads); CI for MRESeeker.

| stratum | n pairs | **MRESeeker** | TargetScanCnn | Seed7mer | Random |
| --- | ---: | ---: | ---: | ---: | ---: |
| all | 21 754 | **0.815** [.807,.822] | 0.674 | 0.555 | 0.493 |
| 3'UTR | 5 144 | **0.852** [.837,.865] | 0.688 | 0.570 | 0.481 |
| CDS | 15 188 | **0.803** [.794,.812] | 0.668 | 0.550 | 0.496 |
| seed-free | 18 138 | **0.779** [.771,.788] | 0.614 | 0.497 | 0.495 |
| seed-novel | 20 952 | **0.811** [.803,.818] | 0.670 | 0.553 | 0.492 |
| seed-shared | 802 | **0.923** [.895,.948] | 0.798 | 0.591 | 0.519 |

MRESeeker leads in every stratum by ≈0.14. Requiring ≥2 reads raises every number slightly
over the unfiltered set (0.806 all), the direction expected if the signal is real.

**Host control.** The same construction applied to *human* miRNAs from the same libraries
gives MRESeeker 0.776 and TargetScanCnn 0.684. Viral miRNAs are therefore not the harder
case, and MRESeeker's margin is **wider** on viral miRNAs than on host ones.

### R2 — Coordinate provenance determines the result

The same model scores 0.815 on read-anchored coordinates and 0.526 on TarBase's coordinates
**for the same experiment**. All 1 550 of TarBase's chimeric KSHV rows come from a single
source — qCLASH, PMID 29386283, TIVE-LTC — which is GSE101978, the nine libraries parsed
here. The two tables are two renderings of one dataset, so differences cannot be attributed
to cells, conditions or protocol.

A note on what is whose: chimera calling is the authors' (read collapsing, chimera
detection, which half is miRNA, the ENST assignment), taken from GEO unmodified. The
**positions are ours** — the stated `.hyb` reference spans match GENCODE v47 only ~37.5% of
the time, so each site is re-anchored by searching the read's own target half in the v47
transcript (found 94.9% of the time), with the stated coordinate used only to break ties
among repeated matches. The comparison below is therefore our sequence-anchored placement
against TarBase's, both derived from the same author-called chimeras.

**Agreement at the interaction level is high; at the site level it is not**
(`tarbase_vs_hyb.py`, on the 1 331 TarBase MREs whose (miRNA, gene) pair the hybrids also
list):

| | agreement |
| --- | --- |
| (miRNA, gene) pairs | **86.3%** (genes: 92.9%) |
| MREs within 50 nt of a chimeric footprint | **6.8%** |
| CDS : 3'UTR on shared pairs | TarBase 1 309 : 22 (59 : 1) vs reads 2.7 : 1 |

A raw agreement rate cannot be read on its own, because the rate attainable by chance
depends on gene length and footprint density. `null_placement.py` therefore scores every
stated coordinate against an explicit null — a position drawn uniformly from the same gene,
scored by the same rule — computed in closed form and unit-tested, with a Monte Carlo
cross-check that reproduces it:

| source of the coordinates | within 50 nt | null | **enrichment** | at 500 nt | at 5 kb |
| --- | ---: | ---: | ---: | ---: | ---: |
| TarBase **qCLASH** — same study, cells and reads | 6.8% | 1.3% | **5.3×** | 1.3× | **0.8×** |
| TarBase **PAR-CLIP** — different studies and cell lines | 35.4% | 0.6% | **61.4×** | 9.6× | 2.5× |
| microT-CNN published — their Hyb + RNAup re-analysis | 39.4% | 2.2% | **17.6×** | 3.1× | 1.3× |

Three things follow.

**The qCLASH import carries little positional information.** It is enriched 5.3× at 50 nt,
so a minority of rows (~7%) genuinely sit on the reads; but the enrichment decays to 1.3× at
500 nt and falls **below 1** at 5 kb. Beyond that small on-read core the stated positions are
no closer to the reads than a random position in the same gene — consistent with the CDS
59 : 1 labelling, since the reads themselves run 2.7 : 1.

**The defect is specific to this one import, not to TarBase.** The PAR-CLIP viral rows are
61× enriched, and they are held to a *harder* test: they come from four other cell lines
(BCBL-1, BC-1, BC-3, DG75) and so have no obligation to coincide with TIVE-LTC footprints at
all. The import that should match best matches worst. The CDS skew is likewise qCLASH-only —
PAR-CLIP rows read ≈0.9 : 1.

**microT-CNN's re-analysis largely repairs the coordinates** (17.6× vs 5.3×) without fully
read-anchoring them, which places it between TarBase and the reads — exactly where its twin
AUC sits.

Gene containment cannot detect any of this: the coordinates are valid genomic positions
inside the correct gene, so that gate passes 8 412/8 412. Three model-independent lines
favour the read-anchored placement: sites are located by the read's own target half matched
base-for-base to the transcript; the canonical seed-site rate is 0.148 versus 0.028; and
seed-site enrichment over shuffled miRNAs is 9.5× versus ~2×. The `.hyb` folding-energy
field is empty throughout, so the reads are not MFE-prefiltered.

Across five renderings of the same underlying evidence, ordered by filtering stringency:

| site set | sites | CDS : 3'UTR | canonical rate | enrichment | MRESeeker twin AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| `microt_twin` (Hyb + RNAup) | 2 747 | 6.3 : 1 | 0.083 | — | 0.631 |
| `viral_twin` (TarBase) | 8 412 | 34.6 : 1 | 0.028 | ~2× | 0.526 |
| `kshv_hyb_min2` (≥2 reads) | 10 880 | 3.0 : 1 | 0.166 | 11.4× | **0.815** |
| `kshv_hyb` (all hybrids) | 26 526 | 2.3 : 1 | 0.148 | 9.5× | 0.806 |
| `hosthyb` (human, same libs) | 29 770 | 1.8 : 1 | 0.222 | 14.2× | 0.776 |

Because `build_windows.py --methods chimeric` selects precisely the qCLASH import — TarBase
holds no other chimeric viral KSHV evidence — `viral_twin` is wholly determined by it, which
is why that arm behaves as one coherent block rather than a mixture.

**The cause is a coordinate-space error, not annotation drift.** The two checks above both
compare TarBase against our rendering of the reads, which invites the objection that the
annotation release differs or that our placement is the wrong one. `coordinate_space.py`
settles it **without using the reads at all** — everything is internal to TarBase's export
plus GENCODE, stratified by method, since both strata come from one export, one assembly and
one pipeline and are read here against one annotation.

| | qCLASH rows (n = 1 520) | PAR-CLIP rows (n = 7 338) |
| --- | ---: | ---: |
| chromosome matches v47 / inside gene span | 99.3% / 100% | 99.9% / 99.9% |
| TarBase's own region label | CDS 1 496, 3'UTR 24 | 3'UTR 4 351, CDS 2 987 |
| **v47 at that exact coordinate: INTRON** | **86.7%** | **0.2%** |
| offset from gene 5′ end (median) | **1 620 nt** | 43 243 nt |
| **offset ≤ spliced transcript length** | **95.4%** | 5.5% |
| offset / gene span (median) | **0.042** | 0.913 |

The assembly is right — chromosome and containment both pass — so a release mismatch is
excluded, and in any case it would move both strata together. Instead the qCLASH rows are
**self-contradictory**: 86.7% are labelled CDS while falling in an intron, which is wrong
against any annotation and needs no reference point of ours. The PAR-CLIP rows in the same
export are 0.2%.

The last two rows identify what the coordinates are. The `.hyb` sources are
**transcript-relative** — the fact that requires `transcripts.py` here. An importer adding a
transcript offset to the gene start without walking exons would place every site within one
spliced-transcript length of the gene's 5′ end, inside the gene, usually in an intron, still
carrying the region label the transcript coordinate implied. That prediction is sharp and it
holds: 95.4% of qCLASH offsets fall within a transcript length (median 4 539 nt) and sit at
4% of the gene span, against 5.5% and 91% for PAR-CLIP, whose coordinates behave like the
genomic positions they are.

This single cause accounts for every observation above — 100% gene containment, the 59 : 1
CDS labelling, the symmetric scatter around the footprints, the weak fine-scale enrichment
(genes where transcript and genomic coordinates nearly coincide), and the below-chance
agreement at 5 kb.

**What this does and does not establish.** The null-model comparisons measure *agreement
between two renderings of one experiment*, not error: no TarBase row is matched to a
particular footprint, "nearest" is an assumption, and qCLASH is not saturating, so a row far
from every footprint could in principle be a real site that went uncaptured. The
coordinate-space test is what removes that hedge for the bulk of the rows — a CDS-labelled
position lying in an intron, bounded by transcript length, is wrong on its own terms
whatever the reads say.

**Recommendation: use TarBase for interactions and primary `.hyb` tables for coordinates.**


### R3 — Comparison with the only prior published evaluation

microT-CNN (*Brief Bioinform* 26(1):bbae678, 2025) is the sole published evaluation of any
model on viral-miRNA→human targeting. It reports recall on positives only, with no
negatives, no AUROC and no competing tool. Its 2 789 sites are published as a supplementary
sheet, so the comparison runs on **its exact set** and both sides share a denominator.

Twin AUC on those 2 747 windows:

| stratum | n pairs | **MRESeeker** | TargetScanCnn | Seed7mer | Random |
| --- | ---: | ---: | ---: | ---: | ---: |
| all | 2 747 | **0.623** [.605,.641] | 0.565 | 0.522 | 0.496 |
| 3'UTR | 381 | **0.696** [.651,.743] | 0.609 | 0.547 | 0.507 |
| CDS | 2 074 | **0.616** [.595,.636] | 0.560 | 0.520 | 0.491 |
| seed-free | 2 519 | **0.591** [.572,.609] | 0.533 | 0.496 | 0.489 |

Interaction-level recall, counted as the paper counts, plus a matched-FPR column in which
every predictor spends the same false-positive rate on the viral negatives:

| | @0.5 | @0.7 | @10% FPR | @30% | @50% |
| --- | ---: | ---: | ---: | ---: | ---: |
| microT-CNN (reported) | 0.510 | 0.312 | n/a | n/a | n/a |
| **MRESeeker** | 0.295 | 0.092 | **0.267** | **0.480** | **0.656** |
| TargetScanCnn | 0.698 | 0.516 | 0.183 | 0.386 | 0.586 |
| Seed7mer | 0.053 | 0.053 | 0.053 | 0.053 | 0.053 |
| Random | 0.542 | 0.341 | 0.123 | 0.335 | 0.534 |

A uniform-random predictor exceeds microT-CNN's published recall at both thresholds. This
does not indicate that model is no better than chance; it shows that **recall on positives
cannot distinguish models**, because it is not paid for by any false-positive budget. The
same effect inverts the ranking: TargetScanCnn leads the raw recall columns and places third
of four on twin AUC. Only the matched-FPR columns support a cross-model comparison, and a
negative-free evaluation cannot enter them, having no FPR. Seed7mer is flat because it is
binary — a single operating point (0.6% FPR, 5.3% recall) that cannot be loosened.

### R4 — Gene-level arm (does this gene interact at all?)

Most published viral-miRNA evidence has no coordinates. `eval_transcript.py` therefore scores
every 50-nt window of a gene's longest 3'UTR and takes the maximum as the pair's score.

| AUROC | n pairs | **MRESeeker** | TargetScanCnn | Seed7mer | **Random** |
| --- | ---: | ---: | ---: | ---: | ---: |
| all | 4 365 | **0.603** | 0.558 | 0.540 | **0.499** |
| EBV | 2 894 | **0.614** | 0.565 | 0.543 | **0.505** |
| KSHV | 1 471 | **0.580** | 0.544 | 0.534 | **0.487** |

The ordering matches the site level, but all values are much lower. This is expected: asking
only *whether* a gene is a target discards localisation, which is what the model provides.
It is also the weakest evidence here — a pair can be genuine while no 3'UTR window contains
the site, since ~76% of chimeric footprints fall outside the 3'UTR. Read as coverage of
non-site-level evidence, not as a headline.

### R5 — Free-response scan: where are the sites, in whole 3'UTRs?

Twin AUC asks a model to rank one positive window above one matched decoy. That is the
right test for discrimination, but it is not the task anyone runs: there you are handed a
transcript and a miRNA repertoire and asked **where the sites are**, with every non-site
window competing. `froc_scan.py` slides a 50-nt window (step 10) across the per-gene
genomic union of 1 260 3'UTRs — 2.98 Mb — and scores it against each of the 20 KSHV
miRNAs: **5 977 100 (window, miRNA) slots, of which 2 567 are positives (0.043%)**.

Adjacent passing windows are merged into one detection, since a window stepping by 10
covers a site ~8×; a positive counts as found if any overlapping window passes. Thresholds
are not comparable across models (TargetScanCnn emits a log K_D, the seed baseline small
integers), so each model's threshold is set to spend the same **false-call budget**,
expressed as a multiple of the 2 567 positives.

| recall / precision | ≤0.1×P | ≤1×P | ≤10×P | ≤100×P |
| --- | ---: | ---: | ---: | ---: |
| **MRESeeker** | **7.60%** / **44.0%** | **18.27%** / **15.7%** | **36.81%** / 3.6% | **65.02%** / 0.75% |
| TargetScanCnn | 1.05% / 9.6% | 6.74% / 6.5% | 24.19% / 2.5% | 37.32% / 0.72% |
| Seed6mer | 0.04% / 6.7% | 1.01% / 5.1% | 21.46% / 3.0% | 21.46% / 3.0% |
| **Random** | 0% / 0% | 0.08% / 0.09% | 0.93% / 0.10% | 9.93% / 0.10% |

Full operating points, including the threshold and false-calls-per-hit, are in
`results/viral_froc_utr3.csv`; the whole 240-point curve behind them is in
`viral_froc_curve_utr3.csv`.

**MRESeeker leads at every budget, and by the widest margin where precision is usable.**
At ≤0.1×P it recovers 195 sites against TargetScanCnn's 27 — 7.2× as many at 4.6× the
precision. TargetScanCnn falls *below* the 6mer baseline at ≤10×P and is level with it at
≤100×P, whereas MRESeeker is 1.7–3× the 6mer throughout.

Three things to read carefully:

- **Precision collapses as recall climbs.** MRESeeker goes 44.0% → 0.75% between the
  strictest and most permissive rung. The 65% recall figure costs 132 false calls per site
  recovered and is bounded by the 10% call-rate ceiling, not by the budget. It is a real
  measurement, not a usable operating point, and should not be quoted without its cost.
- **Seed6mer saturates at 21.5%.** Its score is an integer count, so "≥1 occurrence of the
  6mer" is its only usable cutoff and its last two rungs are identical. That ceiling is
  itself a result: only ~21% of these qCLASH sites contain a canonical 6mer match to their
  own miRNA within the window.
- **`Random` is the floor, at ~0.10% precision** against a 0.043% positive density. The
  2.4× excess is not leakage — it quantifies the generosity of "found if any of ~8
  overlapping windows passes", and applies equally to every model in the table.

A gene-ordering ladder (`viral_froc_ladder_utr3.csv`, 200 permutations) asks how many of
the first N positives exposed each model had found. Recall per rung is flat to three
decimals (MRESeeker at ≤10×P: 0.370, 0.369, 0.370, 0.369, 0.368 across rungs 500–2 500),
so there is no depth dependence to report — the ladder's content is its slope.

## Controls

| control | purpose | outcome |
| --- | --- | --- |
| **ΔmiR-K12-11 mutant** | validates miRNA→site assignment experimentally | miR-K12-11 reads: UI 16 / WT 6 481 / **D11 10** — a 650× drop, while miR-K12-3-5p (11/13 094/7 456) and miR-K12-4-3p (15/10 967/3 868) persist |
| **Host-miRNA arm** | separates "fails on viral miRNAs" from "fails on this assay" | viral 0.806 > host 0.776 ⇒ no viral-specific failure |
| **Random floor** | detects leakage in the twin construction | 0.493–0.501, `twin_p` = 0.917 / 0.145 / 0.664 on the three new sets |
| **Seed7mer floor** | confirms seed strata behave | 0.497 (chance) on seed-free, 0.591 on seed-shared |
| **Seed enrichment vs shuffled miRNAs** | model-independent check that sites are real | 9.5–14.2× on hybrids; ~2× on TarBase |
| **3'UTR length matching** | gene-level max-over-windows otherwise detects UTR length | `Random` AUROC **0.4990** ⇒ arm valid; medians 2 458 vs 2 402 nt |
| **Expression/accessibility matching** | decoy genes are targets of *other* viral miRNAs (7 875 of 19 467) | removes "is this gene expressed" as a shortcut |
| **Regression suite** | every published number is pinned | `check_expected.py` → `OK` |

A deletion mutant is the only one of these that no computational control can replace: it
confirms the miRNA-to-site assignment end to end.

## Limitations

- **Coordinate-level results are KSHV-only.** No EBV hybrid coordinates are publicly
  available; the EBV supplement is pair-level. EBV enters only through TarBase and the
  gene-level arm.
- **No coverage beyond gammaherpesviruses.** VIRmiRNA/VIRmiRtar — the only resource with
  experimentally supported HCMV, HSV-1 and HIV-1 targets — is unreachable at every known
  host (details in `src/viral/README.md`). No currently reachable dataset can answer whether
  the model generalises further.
- **Negatives are unobserved, not verified non-binding.** qCLASH is not saturating, so some
  twins are unobserved positives. This depresses twin AUC, making reported values
  conservative, but twin AUC should not be read as a calibrated binding probability.
- **Windows are genomic.** A site near an exon boundary yields an intron-containing window.
  This is biologically wrong but applied identically to all sets, which is what makes the
  cross-set comparison in R2 valid.
- **FDR figures are set-specific.** Twin sets are balanced 50/50 by construction; at a
  matched 10% FPR MRESeeker's FDR is 0.268 against TargetScanCnn's 0.354, but in a
  genome-wide screen, where true sites are rare, both would be far worse.
- **No score-level comparison with microT-CNN is possible.** Its workbook publishes no
  per-site scores, so its 0.5/0.7 thresholds remain on its own scale; only the matched-FPR
  column is directly comparable.
- **`hosthyb` is subsampled** to 30 000 of 754 477 sites (seed 0) for competitor runtime.
- **Bookkeeping.** 2 747 of microT-CNN's 2 789 sites survive window cutting; its sheet
  resolves to 2 242 distinct pairs where the text says 2 243, so its published fractions are
  quoted over 2 243 rather than recomputed.

## Reproduction

```bash
bash src/viral/fetch_data.sh          # inputs; asserts hg38 + GENCODE, fetches the rest
# build order for every site set: src/viral/README.md §5
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 src/viral/eval_viral.py score
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 src/viral/eval_transcript.py score
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 src/viral/check_expected.py

# free-response arm (R5). predict is the expensive step: MRESeeker ~40 min,
# TargetScanCnn ~11.5 h at 145 rows/s over 5 977 100 rows.
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 src/viral/froc_scan.py build   --arm utr3
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 src/viral/froc_scan.py predict MRESeeker Seed6mer Random --arm utr3
/mnt/raid1/rafail/envs/mirbench/bin/python src/viral/froc_scan.py predict TargetScanCnn_McGeary2019 --arm utr3
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 src/viral/froc_scan.py score   --arm utr3
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 src/viral/froc_scan.py ladder  --arm utr3
```

Outputs: `results/viral_evaluation.csv` (twin AUC, CI, `twin_p`, recall columns),
`results/viral_genelevel.csv`, `results/viral_microt_recall.csv`,
`results/viral_microt_fpr_sweep.csv`, `results/viral_froc_utr3.csv`,
`viral_froc_curve_utr3.csv`, `viral_froc_ladder_utr3.csv`,
`results/figures/panel_viral.{png,svg,pdf}`.
`check_expected.py` pins every number above against `src/viral/expected/`.

## References

- Gay, L. A., *et al.* (2018). qCLASH identifies KSHV microRNA targets in endothelial cells.
  *Journal of Virology* 92, e02138-17. PMID 29386283. GEO GSE101978.
- Ungerleider, N., *et al.* (2021). EBV miRNAs ... immune escape. *PLoS Pathogens* 17,
  e1009217. PMID 33956915.
- Skoufos, G., *et al.* (2024). TarBase-v9.0. *Nucleic Acids Research* 52, D304–D310.
- Zacharopoulou, E., *et al.* (2025). microT-CNN. *Briefings in Bioinformatics* 26, bbae678.
- McGeary, S. E., *et al.* (2019). The biochemical basis of microRNA targeting efficacy.
  *Science* 366, eaav1741.
- Manakov, S. A., *et al.* (2022). Scalable and deep profiling of mRNA targets for individual
  microRNAs with chimeric eCLIP. bioRxiv.
- Gresova, K., *et al.* (2025). miRBench datasets (v6). Zenodo.
