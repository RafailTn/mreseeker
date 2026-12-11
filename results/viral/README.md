# Does MRESeeker generalise to human targets of viral miRNAs?

MRESeeker is a CNN trained only on **human** AGO2 chimeric eCLIP/CLASH data. A virally
encoded miRNA is an out-of-distribution 22-mer, so predicting its human targets is a strict
generalisation test: the model cannot rely on miRNA identity, and — as shown below — largely
cannot rely on the seed either.

This folder reports that test. Procedures are summarised here and specified in
[`src/viral/README.md`](../../src/viral/README.md).

## Summary

1. **The model generalises to viral miRNAs.** On KSHV chimeric reads it reaches twin AUC
   **0.815** (95% CI 0.807–0.822), against 0.674 for TargetScanCnn, 0.576 for a 6mer seed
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
   TarBase's coordinates the same model reads 0.527; on read-anchored coordinates, 0.815.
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
| TarBase v9 | curated MREs | EBV + KSHV | secondary site set (coordinate-level; see Methods, coordinate provenance) |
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

**Seed baseline and the `seed_free` mask use the same 6mer core; the
`seed_shared` / `seed_novel` split is the one defined by a 7mer.** The baseline counts
occurrences of the reverse complement of miRNA nt 2–7 — the core pairing every canonical
site class contains, and so the most permissive seed rule available. `seed_free` is cut
with `sites()`, which scans all four canonical classes — 8mer, 7mer-m8, 7mer-A1 **and the
bare 6mer** — against the positive's own miRNA, so it means "no canonical seed pairing at
all, 6mer included", not "no 7mer". Measured: in the `seed_free` stratum the positives
contain **zero** 6mer occurrences (maximum count 0 on every set). `seed_shared` /
`seed_novel` are separate and *are* a 7mer split: they ask whether the miRNA's 7mer seed
(nt 2–8) is in the model's training repertoire, which is a property of the miRNA rather
than of the window.

So Seed6mer's 0.489–0.498 on `seed_free` is not chance, and not residual 6mer signal — it
is arithmetic. A positive scores exactly 0 there by construction; its twin carries a
different miRNA over the *same* window, and that miRNA does have a 6mer match in a small
share of pairs (0.4% on `host_twin`, 1.4–2.1% elsewhere). The positive therefore never
wins a pair, the rest tie, and twin AUC is exactly half the tie fraction. That identity
reproduces all ten published values to four decimals — e.g. `kshv_hyb_min2_twin`
0.5 × 0.9854 = **0.4927**, `hosthyb_twin` 0.5 × 0.9796 = **0.4898** — so the column needs
no other explanation. The accompanying `twin_p` ≈ 0 is structural for the same reason, not
evidence of signal: the construction lets the baseline lose pairs but never win one, so any
deviation from 0.5 can only go downwards. Read Seed6mer on `seed_free` as a floor behaving
exactly as designed.

**Comparators.** TargetScanCnn (McGeary 2019), a canonical 6mer seed rule, and a
uniform-random predictor, all run through miRBench on identical windows.

### Coordinate provenance: why the primary coordinates are read-anchored, not TarBase's

A methods decision with a measurement behind it, so the measurement is given in full. It
is the justification for scoring the primary sets on coordinates re-derived from the
chimeric reads rather than on the published ones, and for the spliced-window control in
R5. Nothing is removed from the evaluation by placing it here: the site sets it rules out
are still built, scored and pinned, and `viral_twin` remains the uncurated end of the
curation axis throughout the Results. What follows is why it is not the primary.

The same model scores 0.815 on read-anchored coordinates and 0.527 on TarBase's coordinates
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
| `microt_twin` (Hyb + RNAup) | 2 747 | 6.3 : 1 | 0.083 | — | 0.630 |
| `viral_twin` (TarBase) | 8 412 | 34.6 : 1 | 0.028 | ~2× | 0.527 |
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



## Results

### R1 — Primary: KSHV chimeric reads

Twin AUC on `kshv_hyb_min2_twin` (sites with ≥2 chimeric reads); CI for MRESeeker.

| stratum | n pairs | **MRESeeker** | TargetScanCnn | Seed6mer | Random |
| --- | ---: | ---: | ---: | ---: | ---: |
| all | 21 754 | **0.815** [.807,.822] | 0.674 | 0.576 | 0.493 |
| 3'UTR | 5 144 | **0.852** [.837,.865] | 0.688 | 0.593 | 0.481 |
| CDS | 15 188 | **0.803** [.794,.812] | 0.668 | 0.572 | 0.496 |
| seed-free | 18 138 | **0.779** [.771,.788] | 0.614 | 0.493 | 0.495 |
| seed-novel | 20 952 | **0.811** [.803,.818] | 0.670 | 0.574 | 0.492 |
| seed-shared | 802 | **0.923** [.895,.948] | 0.798 | 0.591 | 0.519 |

MRESeeker leads in every stratum by ≈0.14. Requiring ≥2 reads raises every number slightly
over the unfiltered set (0.806 all), the direction expected if the signal is real.

**Host control.** The same construction applied to *human* miRNAs from the same libraries
gives MRESeeker 0.776 and TargetScanCnn 0.684. Viral miRNAs are therefore not the harder
case, and MRESeeker's margin is **wider** on viral miRNAs than on host ones.

### R2 — Comparison with the only prior published evaluation

microT-CNN (*Brief Bioinform* 26(1):bbae678, 2025) is the sole published evaluation of any
model on viral-miRNA→human targeting. It reports recall on positives only, with no
negatives, no AUROC and no competing tool. Its 2 789 sites are published as a supplementary
sheet, so the comparison runs on **its exact set** and both sides share a denominator.

Twin AUC on those 2 747 windows:

| stratum | n pairs | **MRESeeker** | TargetScanCnn | Seed6mer | Random |
| --- | ---: | ---: | ---: | ---: | ---: |
| all | 2 747 | **0.630** [.612,.649] | 0.550 | 0.532 | 0.496 |
| 3'UTR | 381 | **0.693** [.643,.740] | 0.633 | 0.556 | 0.496 |
| CDS | 2 074 | **0.624** [.603,.644] | 0.541 | 0.530 | 0.497 |
| seed-free | 2 519 | **0.599** [.578,.617] | 0.515 | 0.492 | 0.496 |

Interaction-level recall, counted as the paper counts, plus a matched-FPR column in which
every predictor spends the same false-positive rate on the viral negatives:

| | @0.5 | @0.7 | @10% FPR | @30% | @50% |
| --- | ---: | ---: | ---: | ---: | ---: |
| microT-CNN (reported) | 0.510 | 0.312 | n/a | n/a | n/a |
| **MRESeeker** | 0.295 | 0.092 | **0.270** | **0.494** | **0.662** |
| TargetScanCnn | 0.698 | 0.516 | 0.177 | 0.389 | 0.572 |
| Seed6mer | 0.082 | 0.082 | 0.082 | 0.082 | 0.082 |
| Random | 0.542 | 0.341 | 0.124 | 0.336 | 0.534 |

A uniform-random predictor exceeds microT-CNN's published recall at both thresholds. This
does not indicate that model is no better than chance; it shows that **recall on positives
cannot distinguish models**, because it is not paid for by any false-positive budget. The
same effect inverts the ranking: TargetScanCnn leads the raw recall columns and places third
of four on twin AUC. Only the matched-FPR columns support a cross-model comparison, and a
negative-free evaluation cannot enter them, having no FPR. Seed6mer is flat because it is
binary — a single operating point (0.6% FPR, 5.3% recall) that cannot be loosened.

### R3 — Gene-level arm (does this gene interact at all?)

Most published viral-miRNA evidence has no coordinates. `eval_transcript.py` therefore scores
every 50-nt window of a gene's longest 3'UTR and takes the maximum as the pair's score.

| AUROC | n pairs | **MRESeeker** | TargetScanCnn | Seed6mer | **Random** |
| --- | ---: | ---: | ---: | ---: | ---: |
| all | 4 365 | **0.603** | 0.558 | 0.542 | **0.499** |
| EBV | 2 894 | **0.614** | 0.565 | 0.553 | **0.505** |
| KSHV | 1 471 | **0.580** | 0.544 | 0.520 | **0.487** |

The ordering matches the site level, but all values are much lower. This is expected: asking
only *whether* a gene is a target discards localisation, which is what the model provides.
It is also the weakest evidence here — a pair can be genuine while no 3'UTR window contains
the site, since ~76% of chimeric footprints fall outside the 3'UTR. Read as coverage of
non-site-level evidence, not as a headline.

### R4 — Free-response scan: where are the sites, in whole 3'UTRs?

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

### R5 — Does the genomic window convention cost anything? (spliced-window control)

Every window in this folder is cut from genomic hg38 around the MRE midpoint, so a site
near an exon boundary gets intronic bases that are not in the mature mRNA. `spliced_windows.py`
rebuilds the same sites with the 50 nt taken from the **spliced transcript** instead and runs
them through the identical pipeline (`src/viral/README.md` §3g). The sets are parallel, not
replacements.

The comparison has to be made carefully, because two different things change at once:
splicing fixes the *sequence*, but only 87–92% of sites can be placed in spliced space at
all — a site whose midpoint falls in an intron has no transcript position. Separating them
is the whole result.

| MRESeeker twin AUC | genomic, all rows | genomic, **same rows** | spliced | splicing effect |
| --- | ---: | ---: | ---: | ---: |
| `kshv_hyb_min2_twin` | 0.8148 | 0.8434 | 0.8458 | **+0.0023** |
| `kshv_hyb_twin` | 0.8056 | 0.8316 | 0.8293 | **−0.0023** |
| `hosthyb_twin` | 0.7764 | 0.7984 | 0.7996 | **+0.0012** |
| `microt_twin` | 0.6301 | 0.6382 | 0.6453 | **+0.0071** |

**Splicing the window changes essentially nothing. The entire apparent gain is site
selection.** Going from column 1 to column 2 — same genomic sequence, merely restricted to
the placeable sites — moves `kshv_hyb_min2` from 0.815 to 0.843. Actually correcting the
sequence then adds 0.002. The sites that depress the published figure are the ones whose
*midpoint* is intronic, and no choice of window rescues those: they are either mis-placed
coordinates or genuinely intronic contacts, and the model fails on them either way.

Restricting to the pairs whose window **actually changed** confirms it, with the
byte-identical pairs as a built-in noise floor (they differ only through decoy resampling):

| | changed windows | McNemar p | unchanged control |
| --- | ---: | ---: | ---: |
| `kshv_hyb_min2_twin` | 0.8476 → 0.8587 | 0.31 | +0.0010 |
| `kshv_hyb_twin` | 0.8384 → 0.8376 | 0.96 | −0.0025 |
| `hosthyb_twin` | 0.8075 → 0.8035 | 0.65 | +0.0019 |
| `microt_twin` | 0.6097 → 0.6224 | 0.71 | +0.0060 |

**TargetScanCnn reproduces both halves of this independently**, which is what rules out a
MRESeeker-specific explanation. Its splicing effects are −0.0051, −0.0004, +0.0003 and
−0.0004 — nil on all four sets — while the row-selection step moves it +0.017, +0.015,
+0.014 and +0.003. A gain that appears for every model when the site population is
restricted, and for none when only the sequence is corrected, is a statement about the
sites, not about either model.

No arm reaches significance, and every effect sits inside the band the unchanged-window
control traces out. On microT the shift is the largest (+0.038 on 392 pairs) and the only one
worth a second look, but its own control drifts +0.010, so it is not separable from decoy
noise at this n.

**What this licenses.** The genomic-window convention is an inelegance, not a confound: it
is not suppressing the result, and correcting it would not change any conclusion in this
report. It also means the impure-window gap reported under Limitations should be read as a
property of *those sites*, not of the window geometry. The practical consequence is that the
primary sets stay as they are, and this section is the evidence for that choice rather than
an assertion of it.

The spliced sets are scored and pinned alongside the rest (`results/viral_evaluation.csv`,
92 rows; `src/viral/expected/viral_evaluation.tsv`), so the control is reproducible rather
than a one-off check. Adding them left all 141 pre-existing rows bit-identical.

### R6 — Does 550 nt of context help on viral targets? (`ctxFar`)

Every model above reads the labelled 50-nt window. `ctxFar` reads 550 nt: an anchored
readout over the same window, plus a context branch restricted to sequence **beyond
±120 nt**, so the extra input is genuinely extra and not a second look at the window. It is
a human 3'UTR model, trained only on windows placed in the 3'UTR of a MANE-Select
transcript (val AUROC 0.892), and it is scored here on the same twin sets with context cut
for the purpose (`src/viral/ctx_eval.py`, §3h of `src/viral/README.md`;
`results/viral_ctx550.csv`, 290 rows).

Paired on identical twin pairs — the ctx table carries a `row` index into each set, so
MRESeeker's cached predictions are restricted to exactly the rows ctxFar saw:

| set | pairs | ctxFar | MRESeeker | Δ (paired) | 95% CI | sign test |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| `kshv_hyb_min2_twin` | 10 877 | 0.801 | **0.815** | −0.0138 | [−0.021, −0.007] | p = 1e-4 |
| `kshv_hyb_twin` | 26 510 | 0.785 | **0.806** | −0.0204 | [−0.025, −0.016] | p < 1e-4 |
| `hosthyb_twin` | 29 770 | 0.765 | **0.776** | −0.0115 | [−0.016, −0.007] | p < 1e-4 |
| `microt_twin` | 2 747 | 0.627 | 0.630 | −0.0029 | [−0.019, +0.013] | p = 0.76 |
| `viral_twin` | 8 411 | 0.529 | 0.527 | +0.0020 | [−0.010, +0.013] | p = 0.73 |
| `kshv_hyb_min2_twin`, 3'UTR only | 2 572 | 0.827 | **0.852** | −0.0249 | [−0.039, −0.011] | p = 4e-4 |
| `viral_twin`, 3'UTR only | 236 | 0.742 | 0.695 | +0.0466 | [−0.004, +0.102] | p = 0.11 |

**The context model does not beat the 50-nt model on viral targets.** Wherever there are
enough pairs to resolve a difference -- the four qCLASH-derived sets -- it is *behind* by
0.01 to 0.03 twin AUC, significantly so under both a paired bootstrap over pairs and a sign
test over the pairs on which the two disagree. On the three smaller sets the two are
indistinguishable. The one cell that looks like a win, `viral_twin` restricted to 3'UTR
(+0.047), rests on 236 pairs and its CI spans zero; reported because it is the in-domain
cell, not because it is a result.

This is the expected direction for a model trained on the 3'UTR-placed rows only (27-50%
of each training set)
and applied to sites that are ~25:1 CDS here, and the deficit is largest exactly where
MRESeeker is strongest. The useful reading is the negative one: **the curation axis is a
property of the data, not of the architecture.** ctxFar reproduces the same ordering --
`kshv_hyb_min2` 0.80 > `hosthyb` 0.76 > `microt` 0.63 > `host` 0.56 > `viral` 0.53 -- with a
different input length, a different readout and a different training subset. The
coordinate-provenance conclusion in Methods
does not depend on which of the two models is used to reach it.

Two cross-checks fell out of this. MRESeeker's twin AUC on the ctx-restricted rows of every
genomic set reproduces its published value exactly (0.527 / 0.551 / 0.630 / 0.815 for
`viral` / `host` / `microt` / `kshv_hyb_min2`), which is the row restriction verifying
itself; and the context cut's own assertion -- the central 50 nt of every 550-nt row must
equal that row's window -- passed on all 265 190 rows.

Operating points for ctxFar are calibrated on `manakov_test` in its own 550-nt format
rather than on the 50-nt subsample the other predictors use (same held-out human data, the
3'UTR-placed view of it), so its recall columns are matched in *method* but not in rows.
The `calibration` column records which table each threshold came from. Full set of metrics
per predictor, per stratum, in `results/viral_ctx550.csv`: APS, AUROC, twin AUC with
bootstrap CI and exact binomial p, and recall at 0.5 / 0.7 / Youden / 10% FPR.

#### R6b — the same model in the free-response scan, with spliced context

The twin arm asks for a ranking against one decoy. The scan (R4) asks the harder question
with every window competing, and it is the test ctxFar is best suited to: the `utr3` arm
scans whole 3'UTRs, which is the region it was trained on. Context here is cut from the
**mature transcript**, not hg38 -- a genomic cut would cross introns in a multi-exon 3'UTR,
which is the one thing this model's extra input is supposed to be reading past
(`ctx_eval.py froc --arm utr3 --spliced`; `scores_ctxFar_spliced.npy`).

**Coverage first, because it bounds everything else.** A centre with no placement in any
transcript of its gene -- intronic in all of them, or closer than 275 nt to every end --
is scored NaN and can never pass a threshold. 88.5% of the 5 977 100 rows placed, and
**2 075 of 2 567 positives (80.8%)** keep at least one scorable window. So 80.8% is this
arm's recall ceiling, and raw recall over all 2 567 positives understates it by that
factor. Both are given:

| budget (false calls) | ctxFar, all 2 567 | ctxFar, 2 075 shared | MRESeeker, same 2 075 | TargetScanCnn | Seed6mer | Random |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1 x P | 0.060 | 0.074 | **0.077** | 0.013 | 0.000 | 0.000 |
| 1 x P | 0.149 | 0.185 | **0.188** | 0.077 | 0.012 | 0.001 |
| 10 x P | 0.304 | **0.375** | 0.372 | 0.250 | 0.223 | 0.010 |
| 100 x P | 0.494 | 0.612 | **0.655** | 0.374 | 0.223 | 0.102 |

**At the budgets that mean anything, the two are level.** On the positives both models can
see, ctxFar is within 0.003 of MRESeeker at 0.1x and 1x, marginally ahead at 10x (0.375 vs
0.372), and behind only at 100x (0.612 vs 0.655) -- the regime R4 already describes as a
measurement rather than a usable operating point, since precision there is ~1%. Both stay
far above TargetScanCnn at every budget (its best is 0.374, which ctxFar passes at a budget
ten times tighter) and far above the seed rule.

The ladder agrees. At 1x P, rung 2 500: ctxFar 372.8 positives found against MRESeeker's
457.1 raw, which is 461 once divided by the 0.808 ceiling -- level. At 10x P: 758.2 raw,
938 adjusted, against 920.5.

So the extra 500 nt neither helps nor hurts in the scan. Read together with R6, the picture
is consistent: **context does not add detectable information about these sites**, under
either the twin question or the free-response one, and with the context supplied in the form
the model was trained on. The curation axis, not the architecture, is what moves the result.

Two integrity checks on this arm. ctxFar found **zero** of the 492 unreachable positives, as
it must if the NaN masking is exact -- a non-zero count would mean a row it could not see
was scored anyway. And adding it left every pre-existing row of all three
`results/viral_froc_*.csv` tables byte-identical, so the four 50-nt predictors' published
numbers are untouched.

## Controls

| control | purpose | outcome |
| --- | --- | --- |
| **ΔmiR-K12-11 mutant** | validates miRNA→site assignment experimentally | miR-K12-11 reads: UI 16 / WT 6 481 / **D11 10** — a 650× drop, while miR-K12-3-5p (11/13 094/7 456) and miR-K12-4-3p (15/10 967/3 868) persist |
| **Host-miRNA arm** | separates "fails on viral miRNAs" from "fails on this assay" | viral 0.806 > host 0.776 ⇒ no viral-specific failure |
| ~~TarBase host arm~~ | superseded: same purpose, weaker design | `host_twin` pools two PMIDs through TarBase, where `hosthyb_twin` is matched on library, cell line and protocol; still built and scored (`results/viral_evaluation.csv`), no longer shown |
| **Random floor** | detects leakage in the twin construction | 0.493–0.501, `twin_p` = 0.917 / 0.145 / 0.664 on the three new sets |
| **Seed6mer floor** | confirms seed strata behave | 0.493 on seed-free — its arithmetic floor, positives have no 6mer and 98.5% of pairs tie (see Methods) — and 0.617 on seed-shared |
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
- **Windows are genomic, and ~20-27% of them are impure.** `build_windows.py` cuts 50 nt
  from hg38 around the MRE midpoint, so a site within 25 nt of an exon boundary yields a
  window carrying intronic bases absent from the mature mRNA. Measured against each site's
  own `transcript_id`: fully-exonic windows are 78.2% of `kshv_hyb_min2_twin`, 80.5% of
  `kshv_hyb_twin`, 81.2% of `hosthyb_twin` and 73.2% of `microt_twin`. **The effect is
  dilution: every headline value is conservative.** Restricted to fully-exonic windows
  MRESeeker reads 0.843 (vs 0.815 published) on `kshv_hyb_min2_twin` and 0.645 (vs 0.630)
  on `microt_twin`; impure windows read 0.715 and 0.596. TargetScanCnn degrades on the same
  windows, which is what distinguishes corrupted input from a model weakness, and the
  comparison cannot be an artifact of the twin design because a pair's positive and decoy
  share one window sequence. The convention is applied identically to all sets, which is
  what makes the cross-set comparison with the TarBase sets valid. **Cutting the window from spliced
  sequence instead changes nothing measurable** — see R6, which tests it directly. The
  apparent penalty is site selection, not sequence: it is carried by the sites whose
  *midpoint* is intronic, which no choice of window can rescue.
- **10.5% of the microT sites are intronic on their own transcript.** 289 of 2 747 are
  labelled CDS by microT-CNN yet fall in no exon of the `transcript_id` they name, and only
  21.1% are rescued by another isoform of the same gene. This is *not* the coordinate-space
  coordinate-space error documented in Methods — 98.3% lie within one spliced length of the 5' end against 98.9% of exonic
  controls, so that diagnostic does not separate them — and most likely reflects annotation
  drift in their pipeline. They score 0.574, and are retained in `all` rather than dropped.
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

## Data availability

`bash src/viral/fetch_data.sh` retrieves or asserts every input and names what is missing.
Three tiers:

**Public, fetched automatically.** miRBase v22.1 `mature.fa`; GENCODE v47 and hg38
(asserted, not downloaded — set `GENCODE_GTF` / `MRESEEKER_HG38`); the nine GSE101978
`.hyb` tables from GEO; microT-CNN's supplementary table (Europe PMC `PMC11685103`);
Ungerleider's hybrid workbook (`PMC8130916`); the TarBase v9 viral bulk export.

**In the repository.** `cnn_checkpoints/mreseeker.pt`, `src/viral/train_seeds.txt`
(1 001 training seeds), `data/mirbase_mature_hg38.tsv`, and the regression pins in
`src/viral/expected/`.

**The data deposit.** Zenodo record [10.5281/zenodo.25053508](https://doi.org/10.5281/zenodo.25053508) (`mreseeker_viral_data_v1.tar.gz`, 78 MB, sha256 `e46dc1bea7921137b2535ca471babc81050484bca24c464afc0efe772de76b48`), CC-BY-4.0. Unpack it at the repository root; it expands to `data/` only. Two of its inputs cannot be obtained from public sources at all:

| artifact | size | why it cannot be re-derived |
| --- | ---: | --- |
| `data/mirbench_orig/manakov_{test,leftout}.tsv` | 28 MB | re-centred, ARTIFACT-dropped derivatives of the miRBench v6 splits. **Not** the public Zenodo files: against `AGO2_eCLIP_Manakov2022_test.tsv.gz` (Zenodo 14734014) the test split shares only ~177 k of its 324 171 rows, because the windows were re-centred — same 50 nt, different sequence. Substituting the public file would move every matched-FPR and `siteswap` number. |
| `data/viral/tarbase_{viral,host}_sites.tsv` | 4.8 MB | output of a two-step crawl of the TarBase v9 API, which is reachable only at a bare IP (`62.217.122.56`, the paper's alternate host) and will not outlive publication. The bulk export is **not** a substitute: restricted to the same 60 miRNAs it carries 24 894 site keys against the crawl's 16 751 — the crawl is a faithful subset (0 crawl-only keys) but of unexplained extent — and it lacks `method_type`, `validation`, `year` and `treatment`, which the method filtering and host-control pooling use. |

Reproducing from raw data otherwise costs ~1.2 GB of intermediates and ~11.5 h of
TargetScanCnn for the FROC arm alone, so the deposit also carries the derived artifacts
that make verification cheap — the twelve site sets with their `_meta`/`_strata` sidecars,
the cached `pred_*.npy`, and the `froc/utr3/` scan space and score arrays. With those in
place, `eval_viral.py score` and `froc_scan.py score` reproduce the twin-set and FROC
tables in minutes. The gene-level and microT-recall arms need two build steps first --
`microt_sites.py` + `build_windows.py`, and `gene_pairs.py` + `eval_transcript.py build`
(README §5) -- because the deposit carries the site sets, not these two intermediates.
`check_expected.py` pins the result and now fails if any reported CSV is missing rather
than only if its values moved.

**Verified reproducibility.** From an isolated extraction of the tree at the publication
commit, with the prediction caches in place, every committed CSV regenerates
byte-identically — `viral_froc_utr3`, `viral_froc_ladder_utr3`, `viral_froc_curve_utr3`,
`viral_microt_recall`, `viral_microt_fpr_sweep`, `viral_genelevel`. The one exception is
`viral_evaluation.csv`, where `twin_auc`, both CI bounds and every recall column are
bit-identical and only `average_precision` / `roc_auc` (2e-16) and `twin_p` (2e-15) differ
by floating-point reduction order; `check_expected.py`'s tolerance is the correct test for
that file and it passes.

## Reproduction

```bash
bash src/viral/fetch_data.sh          # inputs; asserts hg38 + GENCODE, fetches the rest
# build order for every site set: src/viral/README.md §5
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 src/viral/eval_viral.py score
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 src/viral/eval_transcript.py score
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 src/viral/check_expected.py

# free-response arm (R4). predict is the expensive step: MRESeeker ~40 min,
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
