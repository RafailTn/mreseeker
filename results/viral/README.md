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
   footprint (median offset **16.9 kb**). Scored on TarBase's coordinates the same model
   reads 0.530; scored on read-anchored coordinates, 0.815.
5. **Recall-only evaluation cannot support model claims.** On the one prior published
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
(`seed = sha256(miRNA name)`). Measured on the shipped sets, windows are shared within
pair 100.00%, miRNA-share drift is 0.00000, and both classes carry identical miRNA
repertoires.

**Metric.** `twin_auc` is the paired statistic
`mean[(s_pos > s_neg) + 0.5·(s_pos = s_neg)]` over pairs — the probability a positive
outscores *its own* twin. Chance is 0.5. Significance is the exact binomial test `twin_p`;
the reported interval is a 2 000-draw percentile bootstrap over pairs. Where the two
disagree, `twin_p` is quoted: a bootstrap CI describes the spread of a score vector and does
not test against chance (uniform-random on `host_twin` yields 0.535, CI [0.508, 0.561], at
p = 0.009).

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

The same model scores 0.815 on read-anchored coordinates and 0.530 on TarBase's coordinates
for the same experiment. `tarbase_vs_hyb.py` localises the discrepancy:

| | agreement |
| --- | --- |
| (miRNA, gene) pairs | **86.3%** (genes: 92.9%) |
| MREs within 50 nt of a chimeric footprint | **6.8%** (median offset 16.9 kb; 90th pct 99 kb) |
| CDS : 3'UTR on shared pairs | TarBase 59 : 1 vs reads 2.7 : 1 |

The coordinates are valid genomic positions inside the correct gene, so a gene-containment
check passes 8 412/8 412 and cannot detect this. Three model-independent lines favour the
read-anchored placement: sites are located by the read's own target half matched
base-for-base to the transcript; the canonical seed-site rate is 0.148 versus 0.028; and
seed-site enrichment over shuffled miRNAs is 9.5× versus ~2×. The `.hyb` folding-energy
field is empty throughout, so the reads are not MFE-prefiltered.

Across five renderings of the same underlying evidence, ordered by filtering stringency:

| site set | sites | CDS : 3'UTR | canonical rate | enrichment | MRESeeker twin AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| `microt_twin` (Hyb + RNAup) | 2 747 | 6.3 : 1 | 0.083 | — | 0.631 |
| `viral_twin` (TarBase) | 8 411 | 34.6 : 1 | 0.028 | ~2× | 0.530 |
| `kshv_hyb_min2` (≥2 reads) | 10 880 | 3.0 : 1 | 0.166 | 11.4× | **0.815** |
| `kshv_hyb` (all hybrids) | 26 526 | 2.3 : 1 | 0.148 | 9.5× | 0.806 |
| `hosthyb` (human, same libs) | 29 770 | 1.8 : 1 | 0.222 | 14.2× | 0.776 |

TarBase's export is the outlier rather than the raw data: at 35 : 1 CDS-to-3'UTR and a
canonical rate equal to the shuffled background, it does not resemble the tables it derives
from. **Recommendation: use TarBase for interactions and primary `.hyb` tables for
coordinates.**

### R3 — Comparison with the only prior published evaluation

microT-CNN (*Brief Bioinform* 26(1):bbae678, 2025) is the sole published evaluation of any
model on viral-miRNA→human targeting. It reports recall on positives only, with no
negatives, no AUROC and no competing tool. Its 2 789 sites are published as a supplementary
sheet, so the comparison runs on **its exact set** and both sides share a denominator.

Twin AUC on those 2 747 windows:

| stratum | n pairs | **MRESeeker** | TargetScanCnn | Seed7mer | Random |
| --- | ---: | ---: | ---: | ---: | ---: |
| all | 2 747 | **0.631** [.612,.649] | 0.566 | 0.523 | 0.496 |
| 3'UTR | 374 | **0.719** [.674,.765] | 0.620 | 0.551 | 0.503 |
| CDS | 2 373 | **0.617** [.595,.635] | 0.558 | 0.519 | 0.495 |
| seed-free | 2 518 | **0.598** [.579,.616] | 0.532 | 0.498 | 0.489 |

Interaction-level recall, counted as the paper counts, plus a matched-FPR column in which
every predictor spends the same false-positive rate on the viral negatives:

| | @0.5 | @0.7 | @10% FPR | @30% | @50% |
| --- | ---: | ---: | ---: | ---: | ---: |
| microT-CNN (reported) | 0.510 | 0.312 | n/a | n/a | n/a |
| **MRESeeker** | 0.295 | 0.092 | **0.273** | **0.480** | **0.657** |
| TargetScanCnn | 0.698 | 0.516 | 0.181 | 0.394 | 0.591 |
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
```

Outputs: `results/viral_evaluation.csv` (twin AUC, CI, `twin_p`, recall columns),
`results/viral_genelevel.csv`, `results/viral_microt_recall.csv`,
`results/viral_microt_fpr_sweep.csv`, `results/figures/panel_viral.{png,svg,pdf}`.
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
