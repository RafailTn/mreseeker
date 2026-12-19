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
   budget, recovering **195 sites at 44.0% precision** where TargetScan 7 context++
   recovers 69 at 21.4%, TargetScanS Custom 48 at 17.3% and TargetScanCnn 27 at 9.6%.
   Context++ is the strongest of the three TargetScans here, and it saturates at 18.0%
   recall because it scores only windows holding a canonical seed — a structural ceiling
   MRESeeker doubles at ≤10×P. The conserved-site tool that targetscan.org actually serves
   for a novel miRNA saturates far lower still, at **4.83%**: conservation discards about
   three quarters of the recall available from the seed match, for reasons unrelated to
   targeting; the same contrast replicates on both EBV cell lines (78% and 64% discarded).
   TargetScanCnn does not beat a 6mer baseline on this task; MRESeeker does, by
   1.7–3×.
   Recall in free response is far below twin AUC for every model, and the size of that gap
   is the point.
6. **It replicates on a second virus, in two new cell lines.** No EBV hybrid coordinates
   are published, so the raw CLASH reads were reprocessed from SRA (1 272 699 chimeras;
   our calls recover 88.0% of the authors' top-100 published pairs). EBV in SNU719 reaches
   twin AUC **0.817** [.813,.821] against TargetScanCnn's 0.643 — the same value as KSHV's
   0.815, on a different virus, different cells and a different laboratory's libraries,
   with **37 of 40 EBV miRNAs seed-novel** to the model. The free-response lead holds too:
   2 059 sites against 698 at a matched budget.
7. **Recall-only evaluation cannot support model claims.** On the one prior published
   evaluation of any model on this task, a uniform-random predictor exceeds the reported
   recall at both published thresholds — a property of the metric, not of that model.

## Data

Six sources, all experimental; none derived from a target-prediction tool, which would make
the benchmark circular. Provenance and processing: [`src/viral/README.md`](../../src/viral/README.md).

| source | evidence | scope | used as |
| --- | --- | --- | --- |
| GSE101978 `.hyb` (Gay 2018, PMID 29386283) | qCLASH chimeric reads | KSHV, TIVE-LTC | **primary** site set + host control + knockout control |
| TarBase v9 | curated MREs | EBV + KSHV | secondary site set (coordinate-level; see Methods, coordinate provenance) |
| microT-CNN suppl. `Figure4` (PMC11685103) | the 2 789 sites of the only prior evaluation | EBV + KSHV | like-for-like comparison |
| Ungerleider 2021 suppl. (PMID 33956915) | (miRNA, gene) pairs, no coordinates | EBV + KSHV | gene-level arm |
| GSE147228 raw CLASH reads (Ungerleider 2021), reprocessed | CLASH chimeric reads | EBV, SNU719 + Akata | **second window-level site set** + host control (R2) |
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
uniform-random predictor, all run through miRBench on identical windows. The free-response
arm carries two more, both run from TargetScan's own unmodified Perl and both distinct
from the 2019 CNN:

- **TargetScan 7 context++** — the classic seed-match + context++ pipeline (Agarwal et al.
  2015) applied to a miRNA TargetScan has never annotated, which is the route TargetScan's
  own FAQ points to for a novel miRNA.
- **TargetScanS Custom (conserved)** — the tool targetscan.org actually serves under the
  name "TargetScan Custom": the 5.2-era page that runs TargetScanS (Lewis et al. 2005) and
  reports *conserved* 8mer and 7mer sites only, with no context++ score. Conservation is
  computed from TargetScan's own 84-species 3'UTR alignment and its branch-length
  thresholds.

The two answer different questions — "what does TargetScan's current method say?" versus
"what does a virologist get from the website?" — and the gap between them is itself a
result. [`src/viral/README.md` §3j and §3k](../../src/viral/README.md) give both in full.

Neither appears in the twin panel. There, both emit a row only where a 7mer-or-better site
exists, so the pair is settled by seed presence alone in ~99.95% of cases and the twin AUC
is pinned to the seed baseline by construction rather than measured; §3j gives the
arithmetic. Free response is where the restriction becomes a measurement instead.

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

### R1 — Primary: KSHV chimeric reads, measured two ways

The primary site set is scored by two tests that ask different questions of the same
model. **Twin AUC** (R1a) asks whether it can tell a real site from a matched decoy over
the identical window — the cleanest test of discrimination, and what a published
miRNA-target benchmark normally reports. **Free response** (R1b) hands it whole 3'UTRs and
a miRNA repertoire and asks where the sites are, with every non-site window competing —
the task anyone actually runs. A model can do well on the first and poorly on the second,
and the size of that gap is itself a result, so both are reported rather than one standing
in for the other.

#### R1a — Twin AUC: a site against its matched decoy

Twin AUC on `kshv_hyb_min2_twin` (sites with ≥2 chimeric reads); CI for MRESeeker.

| stratum | n pairs | **MRESeeker** | TargetScanCnn | Seed6mer | Random |
| --- | ---: | ---: | ---: | ---: | ---: |
| all | 21 754 | **0.815** [.807,.822] | 0.674 | 0.576 | 0.493 |
| 3'UTR | 5 144 | **0.852** [.837,.865] | 0.688 | 0.593 | 0.481 |
| CDS | 15 188 | **0.803** [.794,.812] | 0.668 | 0.572 | 0.496 |
| seed-free | 18 138 | **0.779** [.771,.788] | 0.614 | 0.493 | 0.495 |
| seed-novel | 20 952 | **0.811** [.803,.818] | 0.670 | 0.575 | 0.492 |
| seed-shared | 802 | **0.923** [.895,.948] | 0.798 | 0.617 | 0.519 |

MRESeeker leads in every stratum by ≈0.14. Requiring ≥2 reads raises every number slightly
over the unfiltered set (0.806 all), the direction expected if the signal is real.

**Host control.** The same construction applied to *human* miRNAs from the same libraries
gives MRESeeker 0.776 and TargetScanCnn 0.684. Viral miRNAs are therefore not the harder
case, and MRESeeker's margin is **wider** on viral miRNAs than on host ones.

#### R1b — Free response: where are the sites, in whole 3'UTRs?

`froc_scan.py` slides a 50-nt window (step 10) across the per-gene genomic union of
1 260 3'UTRs — 2.98 Mb — and scores it against each of the 20 KSHV miRNAs:
**5 977 100 (window, miRNA) slots, of which 2 567 are positives (0.043%)**.

Adjacent passing windows are merged into one detection, since a window stepping by 10
covers a site ~8×; a positive counts as found if any overlapping window passes. Thresholds
are not comparable across models (TargetScanCnn emits a log K_D, the seed baseline small
integers), so each model's threshold is set to spend the same **false-call budget**,
expressed as a multiple of the 2 567 positives.

| recall / precision | ≤0.1×P | ≤1×P | ≤10×P | ≤100×P |
| --- | ---: | ---: | ---: | ---: |
| **MRESeeker** | **7.60%** / **44.0%** | **18.27%** / **15.7%** | **36.81%** / 3.6% | **65.02%** / 0.75% |
| TargetScan7 context++ | 2.69% / 21.4% | 12.54% / 11.7% | 18.00% / 5.3% | 18.00% / 5.3% |
| TargetScanS Custom (conserved) | 1.87% / 17.3% | 4.83% / 11.2% | 4.83% / 11.2% | 4.83% / 11.2% |
| TargetScanCnn | 1.05% / 9.6% | 6.74% / 6.5% | 24.19% / 2.5% | 37.32% / 0.72% |
| Seed6mer | 0.04% / 6.7% | 1.01% / 5.1% | 21.46% / 3.0% | 21.46% / 3.0% |
| **Random** | 0% / 0% | 0.08% / 0.09% | 0.93% / 0.10% | 9.93% / 0.10% |

Full operating points, including the threshold and false-calls-per-hit, are in
`results/viral_froc_utr3.csv`; the whole 240-point curve behind them is in
`viral_froc_curve_utr3.csv`.

The same comparison on smaller evaluation sets (`froc_scan.py subsets`,
`results/viral_froc_subsets_utr3.csv`): genes are taken in random order until the subset
holds ~N sites, and each subset is scored on its own, with each model's threshold
re-picked inside the subset at **≤1× that subset's own sites in false calls** (and the same
10% call-rate ceiling). Mean ± SD over 200 random gene orderings; whole genes are kept, so
the subsets hold slightly more than N sites. Both this table and its absolute-count version
(true / false positives per cell) are in [`froc_subsets_utr3.md`](froc_subsets_utr3.md).

| recall / precision, ≤1×sites | ~500 sites | ~1 000 sites | ~1 500 sites | ~2 000 sites | ~2 500 sites |
| --- | ---: | ---: | ---: | ---: | ---: |
| **MRESeeker** | **18.8±2.9%** / **16.5±2.1%** | **18.5±1.8%** / **16.0±1.3%** | **18.5±1.0%** / **16.0±0.8%** | **18.4±0.7%** / **15.9±0.6%** | **18.3±0.2%** / **15.9±0.3%** |
| TargetScan7 context++ | 13.2±2.4% / 12.1±1.9% | 13.0±1.5% / 11.8±1.2% | 13.0±0.9% / 11.7±0.8% | 13.0±0.6% / 11.6±0.5% | 12.9±0.2% / 11.5±0.2% |
| TargetScanS Custom | 5.0±1.6% / 11.9±3.7% | 5.1±1.0% / 11.8±2.4% | 5.0±0.7% / 11.7±1.6% | 4.9±0.4% / 11.4±0.9% | 4.9±0.1% / 11.2±0.3% |
| TargetScanCnn | 6.9±1.8% / 6.7±1.6% | 6.8±1.0% / 6.5±0.9% | 6.8±0.7% / 6.5±0.7% | 6.8±0.5% / 6.5±0.4% | 6.8±0.1% / 6.5±0.1% |
| Seed6mer | 1.0±0.6% / 5.2±3.2% | 1.0±0.4% / 5.2±1.8% | 1.0±0.2% / 5.3±1.2% | 1.0±0.2% / 5.2±0.7% | 1.0±0.0% / 5.2±0.2% |
| **Random** | 0.07±0.10% / 0.12±0.17% | 0.08±0.07% / 0.12±0.09% | 0.08±0.04% / 0.11±0.05% | 0.08±0.03% / 0.10±0.03% | 0.08±0.00% / 0.09±0.00% |

The same cells as absolute counts, true / false positives (a site counts once, however
many overlapping windows pass; a false positive is a merged run of passing windows that
touches no site). False positives sit near the ≤1×sites cap by construction, so the
comparison is in the true positives. Seed6mer's integer thresholds cannot spend the whole
budget, and Random, finding 0–2 sites at any admissible threshold, takes the cheapest one.

| true / false positives, ≤1×sites | ~500 sites | ~1,000 sites | ~1,500 sites | ~2,000 sites | ~2,500 sites |
| --- | ---: | ---: | ---: | ---: | ---: |
| MRESeeker | 94.0±14.3 / 476.4±23.6 | 185.4±17.5 / 970.9±27.7 | 278.3±15.4 / 1,465.1±34.2 | 368.8±14.2 / 1,949.0±44.6 | 458.4±5.4 / 2,432.9±56.8 |
| TargetScan7 context++ | 66.0±11.9 / 476.7±22.0 | 130.4±14.5 / 976.0±21.2 | 195.9±14.0 / 1,480.6±17.5 | 259.3±12.0 / 1,977.0±17.2 | 322.1±4.4 / 2,477.8±14.8 |
| TargetScanS Custom | 25.2±8.2 / 186.6±20.1 | 50.7±10.4 / 378.4±25.1 | 75.4±10.3 / 571.0±26.6 | 98.6±8.2 / 768.1±24.5 | 121.9±3.4 / 967.0±9.0 |
| TargetScanCnn | 34.4±8.9 / 478.7±21.5 | 67.8±10.3 / 976.3±22.0 | 102.7±11.0 / 1,473.5±18.6 | 136.2±9.0 / 1,968.9±22.1 | 169.7±3.6 / 2,452.3±17.5 |
| Seed6mer | 5.1±3.2 / 91.3±23.9 | 10.3±3.7 / 187.1±22.8 | 15.5±3.6 / 279.9±23.4 | 20.3±3.0 / 373.2±19.5 | 25.4±1.0 / 467.9±7.6 |
| Random | 0.4±0.5 / 112.8±165.1 | 0.8±0.7 / 473.9±372.8 | 1.2±0.7 / 976.4±452.3 | 1.5±0.6 / 1,512.9±417.6 | 2.0±0.1 / 2,164.2±94.4 |

Neither recall nor precision depends on how many sites the evaluation set holds: every
row is flat, and only the spread narrows as the set grows. The full-scan ≤1×P row above is
the ~2 500 column. MRESeeker's lead over TargetScanCnn (~2.7× recall, ~2.4× precision)
holds at every size, and even on ~500 sites the two never overlap within ±1 SD. Its lead
over context++ is narrower — ~1.4× recall, ~1.4× precision — and the two do overlap within
±1 SD at ~500 sites (18.8±2.9 against 13.2±2.4), so on an evaluation set that small the
separation from the stronger TargetScan is not resolved; from ~1 000 sites upward it is.

**MRESeeker leads at every budget, and by the widest margin where precision is usable.**
At ≤0.1×P it recovers 195 sites against TargetScan7 context++'s 69 and TargetScanCnn's
27 — 2.8× and 7.2× as many, at 2.1× and 4.6× the precision. TargetScanCnn falls *below*
the 6mer baseline at ≤10×P and is level with it at ≤100×P, whereas MRESeeker is 1.7–3× the
6mer throughout.

**The stronger TargetScan is the older one.** Context++ beats the 2019 CNN at both usable
budgets — 69 sites against 27 at ≤0.1×P, 322 against 173 at ≤1×P — so the comparator this
arm was previously measured against was not TargetScan's best showing on the task. It is
reported as a second TargetScan rather than a replacement: the two are different models
(seed-match + context++ features versus a biochemical CNN over 50-nt windows), they are run
from different code in different environments, and they fail in different places. The
ordering also reverses at the loose end, where context++ has already saturated and the CNN
has not.

**And the weakest TargetScan is the one the website hands you.** `TargetScanS Custom` is
the only one of the three that is literally the tool targetscan.org serves for a novel
small RNA, and on the same grid it saturates at **124 of 2 567 sites (4.83%)** against
context++'s 462 (18.0%). Both are restricted to 7mer-or-better sites; the only difference
between them is that this one keeps just the sites whose match is conserved across
TargetScan's 84-species alignment. **Conservation therefore discards about three quarters
of the recall that was reachable from the seed match alone** — and it does so for reasons
that have nothing to do with targeting, since no vertebrate lineage has been under
selection to retain sites for a herpesvirus miRNA. The figure to read here is a property of
the tool's premise, not of its seed matching, which §3j already measures.

Two qualifications matter. First, it is *precise* where it calls — 11.2% at ≤1×P, level
with context++'s 11.7%, and 48 sites against the 2019 CNN's 27 at ≤0.1×P. So the finding is
that it is nearly blind, not that it is inaccurate, and "TargetScan Custom is inaccurate"
would be the wrong reading. Second, the zero-adjacent result is only interpretable because
a **let-7 positive control** was scored through the identical pipeline: 43.8% of its 7mer+
sites came back conserved (238 of 544) against 11.5% for the viral miRNAs (1 528 of
13 259), over the same genes, alignment and thresholds. A broken species list or a missing
phylogeny would also have produced a low viral number, and the control is what separates
the two; `run` refuses its output if let-7 fails. See §3k.

Three things to read carefully:

- **Precision collapses as recall climbs.** MRESeeker goes 44.0% → 0.75% between the
  strictest and most permissive rung. The 65% recall figure costs 132 false calls per site
  recovered and is bounded by the 10% call-rate ceiling, not by the budget. It is a real
  measurement, not a usable operating point, and should not be quoted without its cost.
- **Seed6mer saturates at 21.5%.** Its score is an integer count, so "≥1 occurrence of the
  6mer" is its only usable cutoff and its last two rungs are identical. That ceiling is
  itself a result: only ~21% of these qCLASH sites contain a canonical 6mer match to their
  own miRNA within the window.
- **TargetScan7 context++ saturates at 18.0%, and the ceiling is structural.** It emits a
  score only where there is a 7mer-A1, 7mer-m8 or 8mer, so it cannot call a window it has
  no row for: its last two rungs are identical and it cannot spend a budget past ~8 200
  false calls at any threshold. The cap is predictable from the sites themselves — 17.3%
  of the 3'UTR positives carry a canonical seed match to their own miRNA — and the scan
  lands at 18.0%, the small excess being windows called from a scored site elsewhere
  inside them. This is the same property that keeps the predictor out of the twin panel,
  where it is degenerate rather than informative; see
  [`src/viral/README.md` §3j](../../src/viral/README.md). Read against it, MRESeeker's
  65.0% at ≤100×P is reaching sites no seed-anchored method can reach at all, and its
  36.8% at ≤10×P already doubles the ceiling.
- **`Random` is the floor, at ~0.10% precision** against a 0.043% positive density. The
  2.4× excess is not leakage — it quantifies the generosity of "found if any of ~8
  overlapping windows passes", and applies equally to every model in the table.

**An open discrepancy in how a positive is counted as found.** `froc_scan.index_arm`
attributes a positive spanning `[a, b)` to window centres `b − 25 < p < a + 25`, i.e. the
window must *contain* the MRE. Its own comment derives the overlap rule
(`a − 25 < p < b + 25`) immediately above, and `froc_scan.py`'s module docstring says a
site is covered by "~8" windows at step 10, which is the overlap figure; the implemented
rule gives ~2.5 (median MRE 25 nt). The implementation is therefore stricter than both the
comment and the docstring describe, and it is why 6 of the 2 573 3'UTR positives — those
with an MRE longer than the window — map to no row at all and are dropped, giving
P = 2 567. **No comparison here is affected:** the rule is applied identically to every
predictor, and it changes only which rows count as hits, so it makes recall uniformly
conservative. It is recorded rather than changed because correcting it would move every
number in R1b and R2's free-response tables at once, which is a separate piece of work
with its own re-run; §3j matches the implemented convention so that predicted calls and
observed hits stay commensurable.

A gene-ordering ladder (`viral_froc_ladder_utr3.csv`, 200 permutations) asks how many of
the first N positives exposed each model had found. Recall per rung is flat to three
decimals (MRESeeker at ≤10×P: 0.370, 0.369, 0.370, 0.369, 0.368 across rungs 500–2 500),
so there is no depth dependence to report — the ladder's content is its slope.
### R2 — EBV: the same two tests on a second virus, in two new cell lines

Everything above at coordinate level comes from one virus, one cell line and one
laboratory, which is the single largest threat to it. The EBV supplement publishes pairs
without coordinates, and GEO's processed CLASH tables add nothing — two columns, a pair
and a normalised value. The raw chimeric reads are in SRA, so the coordinates are
recoverable by calling the chimeras again. Reprocessing GSE147228 (22 GB, six libraries)
yields **1 272 699 chimeras** and four EBV site sets in two cell lines, SNU719 (gastric
carcinoma) and Akata (Burkitt's lymphoma), with the human-miRNA hybrids from the same
reads as a protocol-matched host control. Pipeline, gates and the check against the
authors' own published pair list: [`src/viral/README.md` §3i](../../src/viral/README.md).

**This is a replication, not a re-reading of the same data.** A different virus, different
miRNAs, different cells, a different laboratory's library prep — and our own chimera
calling rather than author-processed `.hyb` tables. **37 of 40 EBV miRNAs are seed-novel to
the model**, so the EBV arm is very nearly a held-out-seed test by construction.

**Twin AUC**, both read-support tiers, CI for MRESeeker:

| set | n pairs | **MRESeeker** | TargetScanCnn | Seed6mer | Random |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ebv_snu719_min2_twin` | 37 571 | **0.817** [.813,.821] | 0.643 | 0.578 | 0.502 |
| `ebv_akata_min2_twin` | 239 | **0.874** [.833,.916] | 0.787 | 0.680 | 0.515 |
| `ebv_snu719_twin` (≥1 read) | 87 520 | **0.797** [.794,.799] | 0.638 | 0.560 | 0.501 |
| `ebv_akata_twin` (≥1 read) | 1 729 | **0.820** [.802,.839] | 0.667 | 0.599 | 0.524 |
| *KSHV `min2`, for reference* | *21 754* | *0.815* | *0.674* | *0.576* | *0.493* |

SNU719 lands at **0.817** against KSHV's 0.815 — the same number on a second virus, with a
CI four times tighter because the set is 1.7× larger. Requiring ≥2 reads raises every
value, as on KSHV. MRESeeker's margin over TargetScanCnn is **wider** here than on KSHV
(+0.174 vs +0.141).

**Strata on `ebv_snu719_min2_twin`**, the set large enough to carry them:

| stratum | n pairs | **MRESeeker** | TargetScanCnn | Seed6mer | Random |
| --- | ---: | ---: | ---: | ---: | ---: |
| all | 37 571 | **0.817** [.813,.821] | 0.643 | 0.578 | 0.502 |
| 3'UTR | 15 815 | **0.852** [.846,.857] | 0.655 | 0.598 | 0.499 |
| CDS | 19 925 | **0.794** [.788,.800] | 0.635 | 0.564 | 0.503 |
| seed-free | 31 309 | **0.781** [.777,.786] | 0.575 | 0.494 | 0.500 |
| seed-novel | 37 326 | **0.817** [.813,.821] | 0.642 | 0.577 | 0.502 |
| seed-shared | 245 | **0.878** [.837,.918] | 0.763 | 0.671 | 0.498 |

The stratum pattern reproduces KSHV's exactly: 3'UTR above CDS, seed-free well above
chance, seed-shared highest. On the 31 309 pairs with no canonical seed match MRESeeker
holds **0.781** while Seed6mer sits at its arithmetic floor (0.494) and TargetScanCnn
falls to 0.575 — the same ordering, on miRNAs the model has never seen a seed for.

**Host control, from the same libraries.** Human-miRNA hybrids give MRESeeker 0.839
(SNU719) and 0.887 (Akata), against TargetScanCnn's 0.725 and 0.771. As on KSHV, the
viral miRNAs are not the easier case for the model relative to its competitor, and the
EBV numbers are not an artifact of these libraries being unusually clean.

**Free-response scan, EBV 3'UTRs.** The same construction as R1b, per cell line. SNU719 is
4 866 genes / 13.53 Mb / 40 miRNAs = **54 215 640 (window, miRNA) slots** — 9.1× the KSHV
scan — of which 12 640 are positives; Akata is 82 genes / 0.26 Mb / 27 miRNAs = 699 273
slots and 109 positives.

| SNU719, recall / precision | ≤0.1×P | ≤1×P | ≤10×P | ≤100×P |
| --- | ---: | ---: | ---: | ---: |
| **MRESeeker** | **5.93%** / **38.3%** | **16.29%** / **14.3%** | **33.34%** / **3.2%** | **56.49%** / 0.58% |
| TargetScan7 context++ | 2.36% / 19.1% | 9.49% / 8.7% | 17.27% / 3.1% | 17.27% / 3.1% |
| TargetScanS Custom (conserved) | 0.61% / 5.8% | 3.82% / 6.0% | 3.82% / 6.0% | 3.82% / 6.0% |
| TargetScanCnn | 0.82% / 7.7% | 5.52% / 5.4% | 19.40% / 1.9% | 37.98% / 0.39% |
| Seed6mer | 0.13% / 8.8% | 1.07% / 3.3% | 1.07% / 3.3% | 21.95% / **1.7%** |
| **Random** | 0% / 0% | 0.01% / 0.01% | 0.40% / 0.04% | 3.98% / 0.04% |

| Akata, recall / precision | ≤0.1×P | ≤1×P | ≤10×P | ≤100×P |
| --- | ---: | ---: | ---: | ---: |
| **MRESeeker** | **24.8%** / **75.0%** | **56.0%** / **36.5%** | **65.1%** / **6.1%** | **77.1%** / 0.80% |
| TargetScan7 context++ | 11.9% / 59.1% | 29.4% / 23.5% | 43.1% / **7.5%** | 43.1% / **7.5%** |
| TargetScanS Custom (conserved) | 0% / 0% | 13.8% / 12.9% | 15.6% / 10.9% | 15.6% / 10.9% |
| TargetScanCnn | 0.9% / 50.0% | 10.1% / 9.2% | 44.0% / 4.3% | 62.4% / 0.72% |
| Seed6mer | 0% / 0% | 0.9% / 1.4% | 0.9% / 1.4% | 46.8% / 2.2% |
| **Random** | 0% / 0% | 0% / 0% | 0% / 0% | 1.8% / 0.02% |

The R1b result holds on both cell lines: MRESeeker leads at every budget, by the widest
factor where precision is usable. At the matched ≤1×P budget it recovers **2 059 sites
against TargetScanCnn's 698** on SNU719 (2.9×, at 2.6× the precision) and **61 against 11**
on Akata (5.5×, at 4.0×). TargetScanCnn again fails to clear the 6mer baseline on
precision at the permissive rungs, while MRESeeker clears it throughout. Operating points
are in `results/viral_froc_ebv_{snu719,akata}_min2_utr3.csv`, the curves in the matching
`_curve_` files, and SNU719's gene-subset tables — recall/precision and absolute counts,
200 random gene orderings — in
[`froc_subsets_ebv_snu719_min2_utr3.md`](froc_subsets_ebv_snu719_min2_utr3.md).

**R1b's two TargetScan findings both replicate on SNU719.** Context++ is again the stronger
of the two TargetScans at every usable budget — **298 sites against the CNN's 104** at
≤0.1×P and **1 200 against 698** at ≤1×P — so on EBV as on KSHV the arm's original
comparator was not TargetScan at its best. And it again saturates: 2 183 sites, **17.27%**
of the 12 640 positives, with no threshold reaching further, against the **17.0%** of
SNU719's 3'UTR positives that carry a canonical 7mer-or-better site. MRESeeker's lead over
context++ is 2.5× at ≤0.1×P (749 vs 298) and 1.7× at ≤1×P, narrower than its 2.9× over the
CNN but in the same direction, and context++ is the only one of the five that stops
gaining sites past the ≤10×P rung.

**And the conservation result replicates on both cell lines.** The two TargetScan arms see
exactly the same 7mer-or-better sites, so the gap between them isolates the conservation
filter alone. On SNU719 it takes the reachable recall from 2 183 sites (17.27%) down to
**483 (3.82%)**, discarding 78%; on Akata from 47 (43.1%) to **17 (15.6%)**, discarding
64%; on KSHV from 462 (18.00%) to **124 (4.83%)**, discarding 73%. In each case the let-7
positive control separates cleanly from the viral miRNAs over the same genes, alignment and
thresholds — 43.8% vs 11.5% of 7mer+ sites conserved on KSHV, 45.0% vs 15.8% on Akata,
41.1% vs 12.2% on SNU719 — so the low viral numbers are the conservation filter behaving as
designed on a miRNA no vertebrate lineage has ever been selected to accommodate, not a
broken species list or phylogeny. Where it does call, it is about as precise as context++
(6.0% vs 8.7% at ≤1×P on SNU719, 12.9% vs 23.5% on Akata): the finding is that the tool the
website hands you is nearly blind to these sites, not that it is inaccurate. Two cells
deserve care — Akata's ≤0.1×P is **0 of 109** because that budget permits a single false
call and the arm's sparse high-branch-length head does not clear it, and SNU719's 0.61% at
≤0.1×P rests on 77 hits.

**Akata moves the ceiling, which is the sharper test of it.** Context++ saturates there at
47 of 109 sites (**43.1%**) rather than ~18%, against the **42.7%** of Akata's 3'UTR
positives that carry a canonical 7mer-or-better site. So across three scans the ceiling
tracks the seed-bearing fraction — 18.0% vs 17.3% on KSHV, 17.3% vs 17.0% on SNU719, 43.1%
vs 42.7% here — rather than sitting at a fixed value, which is what makes it structural
rather than a coincidence of one dataset. It also puts context++ ahead of MRESeeker on
precision at the two loose rungs (7.5% vs 6.1% at ≤10×P), the only cell where that happens
in this arm: once it has spent its 583 false calls it stops, while MRESeeker keeps calling.
Read Akata's context++ row with the same caution as the rest of that table — 13 hits at
≤0.1×P, and no ladder or gene-subset row, since 109 positives is below the smallest rung
(500) for every model.

Four things to read carefully:

- **Akata is small.** 239 twin pairs and 109 scanned positives, because its three
  libraries yielded 100 904 chimeras to SNU719's 1 171 795 — a depth difference in the
  libraries, not the pipeline. Its twin AUC CI spans .833–.916. Read Akata as consistent
  with SNU719, never as a precise value, and note that at ≤0.1×P its 75.0% precision rests
  on 27 hits and 9 false calls.
- **3 194 of SNU719's 15 834 positives (20%) are outside the scanned union** and are not
  counted in the recall denominator. The scan covers the per-gene genomic union of 3'UTRs
  it could build; sites on transcripts that contribute no usable 3'UTR interval cannot be
  found by construction, so excluding them is correct, but it means the denominator is
  12 640, not 15 834.
- **Precision is lower than KSHV's at matched budget** (14.3% vs 15.7% at ≤1×P) on a scan
  with 4.9× the positives. The positive density is comparable (0.023% vs 0.043%); the
  difference is that the EBV repertoire is twice as large, so every window is scored
  against 40 miRNAs rather than 20 and each one is a chance to be wrong.
- **Seed6mer's ceiling moves between cell lines** — 22.0% of SNU719's scanned sites
  contain a canonical 6mer match to their own miRNA, against 46.8% of Akata's and 21.5% of
  KSHV's. The EBV BART miRNAs are not uniformly more or less canonical than KSHV's; the
  depth difference between the two EBV sets is doing the work.

Akata has no ladder or gene-subset table: 109 positives is below the smallest rung (500),
and `froc_scan.py` now reports that rather than writing an empty file. SNU719's ladder
(`viral_froc_ladder_ebv_snu719_min2_utr3.csv`, 200 permutations) is flat to three decimals
as KSHV's is, context++ aside, whose recall drifts by 0.0007 across the whole range.
Genes are taken in a random order and the question at each rung is how many of the first N
positives exposed a model had found. SNU719's rungs run to 12 500 rather
than stopping at the KSHV-sized 2 500, which is only 20% of its 12 640 positives:

| sites found of the first N exposed, ≤1×P | 500 | 1,000 | 1,500 | 2,000 | 2,500 | 5,000 | 7,500 | 10,000 | 12,500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MRESeeker** | **82.1** | **162.1** | **242.8** | **323.6** | **405.5** | **807.6** | **1,214.8** | **1,624.8** | **2,035.9** |
| TargetScan7 context++ | 47.1 | 93.1 | 140.7 | 186.6 | 233.7 | 469.7 | 708.5 | 948.1 | 1,186.2 |
| TargetScanS Custom (conserved) | 19.5 | 38.8 | 57.3 | 75.7 | 93.8 | 189.8 | 285.3 | 381.6 | 477.8 |
| TargetScanCnn | 28.0 | 54.5 | 81.4 | 108.8 | 136.2 | 271.5 | 411.0 | 550.1 | 689.6 |
| Seed6mer | 5.8 | 11.1 | 16.5 | 21.9 | 27.4 | 53.2 | 79.3 | 106.5 | 133.5 |
| Random | 0.0 | 0.1 | 0.1 | 0.1 | 0.2 | 0.3 | 0.5 | 0.8 | 1.0 |

Every row is linear in N, which is the point: recall is 0.1642 … 0.1629 for MRESeeker,
0.0942 … 0.0949 for context++ and 0.0560 … 0.0552 for TargetScanCnn across a 25-fold range
of depth, so there is no depth dependence even over the whole dataset, and both leads —
~2.9× over the CNN, ~1.7× over context++ — are flat. The 12 500 rung is
98.9% of all positives, so it is the whole-scan number rather than a sample.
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
### R4 — Comparison with the only prior published evaluation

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

## Controls

| control | purpose | outcome |
| --- | --- | --- |
| **ΔmiR-K12-11 mutant** | validates miRNA→site assignment experimentally | miR-K12-11 reads: UI 16 / WT 6 481 / **D11 10** — a 650× drop, while miR-K12-3-5p (11/13 094/7 456) and miR-K12-4-3p (15/10 967/3 868) persist |
| **Host-miRNA arm** | separates "fails on viral miRNAs" from "fails on this assay" | viral 0.806 > host 0.776 ⇒ no viral-specific failure |
| **EBV host-miRNA arm** | the same separation, on the reprocessed EBV libraries | MRESeeker 0.839 (SNU719) / 0.887 (Akata) vs TargetScanCnn 0.725 / 0.771 — same ordering, same margin |
| **Published-pair recovery (EBV)** | does our own chimera calling reproduce the authors' calls? | 0.880 / 0.860 recall of their top-100 pairs (SNU719 / Akata), decaying monotonically into their single-read tail; a flat profile would indicate noise |
| ~~TarBase host arm~~ | superseded: same purpose, weaker design | `host_twin` pools two PMIDs through TarBase, where `hosthyb_twin` is matched on library, cell line and protocol; still built and scored (`results/viral_evaluation.csv`), no longer shown |
| **Random floor** | detects leakage in the twin construction | 0.493–0.501 on the KSHV sets (`twin_p` 0.917 / 0.145 / 0.664) and 0.500–0.524 on the six EBV sets |
| **Seed6mer floor** | confirms seed strata behave | 0.493 on seed-free — its arithmetic floor, positives have no 6mer and 98.5% of pairs tie (see Methods) — and 0.617 on seed-shared |
| **Seed enrichment vs shuffled miRNAs** | model-independent check that sites are real | 9.5–14.2× on KSHV hybrids, 8.7–31.0× on the six EBV sets (rising with read support, as it should); ~2× on TarBase |
| **3'UTR length matching** | gene-level max-over-windows otherwise detects UTR length | `Random` AUROC **0.4990** ⇒ arm valid; medians 2 458 vs 2 402 nt |
| **Expression/accessibility matching** | decoy genes are targets of *other* viral miRNAs (7 875 of 19 467) | removes "is this gene expressed" as a shortcut |
| **Regression suite** | catches a moved number *and* a mistranscribed one | `check_expected.py` → `OK`: eight reported CSVs value by value against `src/viral/expected/`, plus the 95 table cells of R1a here and §3.1–3.3 of `paper_el.md` against those CSVs |

A deletion mutant is the only one of these that no computational control can replace: it
confirms the miRNA-to-site assignment end to end.

## Limitations

- **Coordinate-level results cover two gammaherpesviruses, by reprocessing.** No EBV
  hybrid *coordinates* are published — the supplement and the GEO processed tables are both
  pair-level — so the EBV window-level arm (R2) exists only because the raw CLASH reads
  were re-called from SRA here. It therefore rests on our chimera calling rather than an
  author-processed table. That is checked, not assumed: our calls recover 88.0% of the
  authors' top-100 published pairs with a monotone decay into their single-read tail
  (`src/viral/README.md` §3i). But the EBV arm cannot be rebuilt by `fetch_data.sh`, and it
  is not in the Zenodo deposit.
- **The EBV cell lines are very unequal.** SNU719 carries 37 571 twin pairs and Akata 239,
  from 1 171 795 and 100 904 chimeras respectively. Every Akata figure is indicative;
  SNU719 is the one that bears weight.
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
  sequence instead changes nothing measurable** — see R5, which tests it directly. The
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

**Deposited separately, not rebuilt: the EBV CLASH arm (R2).** Rebuilding it from the
reads needs the six GSE147228 SRA runs (22 GB), an `sra-tools` + `cutadapt` + `bowtie2`
environment, an 820 MB index (~1 h) and ~6 h of alignment and chimera calling, followed by
~12 h of TargetScanCnn at 56 workers for the SNU719 scan. `fetch_data.sh` does none of
that. Instead the pipeline's outputs are deposited in two archives, so R2 can be checked
without it:

Zenodo record [10.5281/zenodo.25240227](https://doi.org/10.5281/zenodo.25240227),
CC-BY-4.0. Both expand to `data/` under the repository root.

| archive | download | on disk | sha256 | holds | covers |
| --- | ---: | ---: | --- | --- | --- |
| `mreseeker_viral_ebv_v2.tar.gz` | 33 MB | 172 MB | `d79c6d30…fba95c2` | the called sites per cell line, the six twin sets, the twin prediction caches | the twin-AUC half of R2 |
| `mreseeker_viral_ebv_scan_v2.tar.gz` | 458 MB | 894 MB | `393e08b1…7c6b4c11` | both scan spaces and all four score arrays per arm | the free-response half |

The first is fetched whenever an EBV twin set is missing. The second is opt-in
(`MRESEEKER_VIRAL_EBV_SCAN=1`), because it is large and only needed to re-derive the FROC
tables rather than read them. Set `MRESEEKER_VIRAL_EBV_DEPOSIT` or
`MRESEEKER_VIRAL_EBV_SCAN_DEPOSIT` to a local copy to skip either download. The pipeline
itself is committed (`src/viral/ebv_clash/`, README §3i) for anyone who wants to rebuild
the sites from the reads rather than trust the deposit.

Every number quoted in R2 also sits in a tracked CSV — `viral_froc_{,curve_,ladder_}ebv_*`
and `viral_evaluation.csv` — so the tables can be rebuilt and audited with no download at
all. `check_expected.py` pins the twin-AUC rows; the EBV FROC CSVs stay out of that
script's list so the check still passes for anyone who fetched only the first
archive — so an EBV number in R2 is reproducible from its CSV but is *not* pinned, and
moves silently if the arm is rebuilt.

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
`check_expected.py` pins the result: every reported CSV is compared value by value, and
its absence is its own failure rather than a silent pass.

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
MB="pixi run --frozen --manifest-path dependencies/mirbench/pixi.toml python3"

bash src/viral/fetch_data.sh          # inputs; asserts hg38 + GENCODE, fetches the rest
# build order for every site set: src/viral/README.md §5
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 src/viral/eval_viral.py score
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 src/viral/eval_transcript.py score
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 src/viral/check_expected.py

# free-response arm (R1b). predict is the expensive step: MRESeeker ~40 min,
# TargetScanCnn ~11.5 h at 145 rows/s over 5 977 100 rows.
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 src/viral/froc_scan.py build   --arm utr3
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 src/viral/froc_scan.py predict MRESeeker Seed6mer Random --arm utr3
$MB src/viral/froc_scan.py predict TargetScanCnn_McGeary2019 --arm utr3
# TargetScan 7 context++ (src/viral/README.md §3j), the fourth comparator on this arm.
# It drives TargetScan's own Perl in dependencies/targetscan; run is ~25 min, mostly RNAplfold.
for cmd in prepare run project; do
  pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 \
        src/viral/targetscan_context.py $cmd --arm utr3
done
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 src/viral/froc_scan.py score   --arm utr3
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 src/viral/froc_scan.py ladder  --arm utr3
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 src/viral/froc_scan.py subsets --arm utr3

# EBV arm (R2). The site sets come from src/viral/README.md §5; everything below runs from
# them. --workers shards the miRBench encoder and TF inference: ~1 290 rows/s on 56 workers
# against ~120 serial, which is ~12 h rather than 5 days on SNU719's 54.2 M rows.
for ds in ebv_akata_min2 ebv_snu719_min2; do
  pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 \
        src/viral/froc_scan.py build --arm utr3 --dataset $ds
  pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 \
        src/viral/froc_scan.py predict MRESeeker Seed6mer Random --arm utr3 --dataset $ds
  $MB src/viral/froc_scan.py predict \
        TargetScanCnn_McGeary2019 --arm utr3 --dataset $ds --workers 56
  for cmd in score ladder subsets; do
    pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 \
          src/viral/froc_scan.py $cmd --arm utr3 --dataset $ds
  done
done
# context++ on both EBV cell lines: ~1 h on SNU719 (RNAplfold over 7 272 3'UTRs), under a
# minute on Akata's 88. Re-score so the new column enters the tables.
for ds in ebv_akata_min2 ebv_snu719_min2; do
  for cmd in prepare run project; do
    pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 \
          src/viral/targetscan_context.py $cmd --arm utr3 --dataset $ds
  done
  for cmd in score ladder subsets; do
    pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 \
          src/viral/froc_scan.py $cmd --arm utr3 --dataset $ds
  done
done
```

Outputs: `results/viral_evaluation.csv` (twin AUC, CI, `twin_p`, recall columns),
`results/viral_genelevel.csv`, `results/viral_microt_recall.csv`,
`results/viral_microt_fpr_sweep.csv`, `results/viral_froc_utr3.csv`,
`viral_froc_curve_utr3.csv`, `viral_froc_ladder_utr3.csv`,
`results/figures/panel_viral.{png,svg,pdf}`.
`check_expected.py` pins every CSV above against `src/viral/expected/`, value by value,
and re-derives the tables of R1a and of `paper_el.md` §3.1–3.3 from them. What it does
**not** cover: numbers that appear only in prose (the coordinate-provenance percentages,
the deletion-mutant read counts, the seed-enrichment ratios, the host-arm and spliced-window
deltas) and the EBV FROC CSVs. Those are reproducible from the scripts named beside them,
but a change in them does not fail this script.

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
