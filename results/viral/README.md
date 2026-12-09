# Can MRESeeker find human targets of *viral* miRNAs?

MRESeeker was trained only on human chimeric CLASH/eCLIP data. A virally encoded miRNA is
an out-of-distribution 22-mer, so this is a strict generalisation test: the model cannot
lean on miRNA identity, and — as it turns out — mostly cannot lean on the seed either.

## Why this benchmark did not already exist

One published study evaluates any model on viral-miRNA → human-gene targeting:
[microT-CNN, *Brief Bioinform* 26(1):bbae678 (2025)](https://academic.oup.com/bib/article/26/1/bbae678/7934991).
Its viral evaluation is **recall-only on positives** — no negatives, no AUROC, and no
comparison against any other tool (every competitor comparison in that paper is on host
data). It reports 1145/2243 interactions at score > 0.5 (~50%), 700 (~30%) at > 0.7, and
204 of 846 viral MREs, over 2789 EBV/KSHV (q)CLASH binding sites from 23 viral miRNAs
drawn from [DIANA-TarBase v9.0](https://academic.oup.com/nar/article/52/D1/D304/7438911).
Recall alone cannot distinguish a good model from one that scores everything highly, so
this folder adds the negatives and the head-to-head.

## What it found

### On microT-CNN's own evaluation set

The paper's 2789 EBV/KSHV sites turned out to be published after all, with hg38
coordinates, as the `Figure4` sheet of its supplementary data table (`microt_sites.py`
reproduces all three of its headline counts: 2789 sites, 2243 interactions, 23 miRNAs).
So the primary result sits on *their* set, not a reconstruction of it.

Twin AUC (95% bootstrap CI; `twin_p` = exact binomial test against chance), 2747 sites
after de-duplication:

| stratum | n pairs | **MRESeeker** | TargetScanCnn | Seed7mer | Random |
| --- | ---: | ---: | ---: | ---: | ---: |
| all | 2747 | **0.631** [.612,.649] | 0.566 | 0.524 | 0.496 |
| 3'UTR | 374 | **0.719** [.671,.767] | 0.620 | 0.551 | 0.503 |
| CDS | 2373 | **0.617** [.596,.638] | 0.558 | 0.519 | 0.495 |
| seed-free | 2518 | **0.598** [.578,.618] | 0.532 | 0.498 | 0.489 |

MRESeeker leads every stratum. On seed-free sites -- the ones microT-CNN's "beyond
canonical sites" claim is about -- it scores 0.598 while seed matching is at chance by
construction and TargetScanCnn reaches 0.532. 22 of the 23 miRNAs carry a seed the model
never saw in training, so this is not seed recall.

### Recall, on the same 2243 interactions

`microt_recall.py` rolls site scores up to the interaction, which is how the paper counts,
so for the first time the denominator is shared:

| | interactions @0.5 | @0.7 | @10% FPR (matched) |
| --- | ---: | ---: | ---: |
| microT-CNN (reported) | 0.510 | 0.312 | not computable |
| MRESeeker | 0.295 | 0.092 | **0.273** |
| TargetScanCnn | 0.698 | 0.516 | 0.181 |
| **Random** | **0.542** | **0.341** | 0.123 |

The matched column holds each predictor to 10% FPR **on the viral negatives themselves**.
Calibrating the same budget on held-out human data instead gives MRESeeker 0.318 and
TargetScanCnn 0.171 -- but those thresholds realise 13.8% and 8.8% FPR here, so they are
not the same operating point and the pair is not comparable. Both calibrations are in
`results/viral_microt_fpr_sweep.csv`, tagged by `calibrated_on`; quote the human-calibrated
one only for "what you would get deploying this", and say what FPR it actually spends.

**A uniform-random predictor clears microT-CNN's published recall at both thresholds.**
That is not evidence their model is no better than noise -- it is evidence that the metric
they report cannot tell the difference. Recall on positives has no negatives to pay for it,
so it rewards any model that scores freely: TargetScanCnn tops the raw columns and places
third of four on twin AUC. Only the matched-FPR column supports a cross-model comparison,
and microT-CNN cannot appear in it, because an evaluation with no negatives has no FPR.

### Recall as the operating point is loosened

`microt_recall.py` also sweeps the matched FPR from 10% to 50%. Interaction-level recall,
with the threshold set on the viral negatives so every predictor spends exactly the same
false-positive rate (`results/viral_microt_fpr_sweep.csv` also carries the human-calibrated
variant and the per-point FDR):

| matched FPR | **MRESeeker** | TargetScanCnn | Seed7mer | Random |
| ---: | ---: | ---: | ---: | ---: |
| 10% | **0.273** | 0.181 | 0.053 | 0.123 |
| 20% | **0.387** | 0.295 | 0.053 | 0.233 |
| 30% | **0.480** | 0.394 | 0.053 | 0.335 |
| 40% | **0.574** | 0.491 | 0.053 | 0.430 |
| 50% | **0.657** | 0.591 | 0.053 | 0.534 |

MRESeeker leads at every point, by 9-11 points over TargetScanCnn and 12-15 over Random.
Seed7mer is flat because it is binary: it has one operating point (0.6% FPR, 5.3% recall)
and cannot be loosened at all.

Two things this makes visible that a single operating point hides:

- **Check what the budget actually buys.** When the threshold is bought on held-out *human*
  data -- the only thing you could deploy -- the realised FPR on viral negatives is not the
  budget. At a 10% budget MRESeeker realises 13.8% and TargetScanCnn 8.8%, so part of
  MRESeeker's lead in that table is paid for with false positives. Its lead survives the
  correction (0.273 vs 0.181), but it has to be checked rather than assumed -- and the
  mismatch also flips the FDR comparison, which reads 0.304 vs 0.341 the wrong way round
  when the two models are not actually at the same operating point.
- **FDR is not the budget.** At a matched 10% FPR, MRESeeker's FDR on this set is 0.268,
  against TargetScanCnn's 0.354, rising to 0.455 at 50%. Those numbers hold only because the twin sets are balanced 50/50
  by construction. In a genome-wide screen, where real sites are rare, the FDR at the same
  thresholds would be far worse -- do not carry them over.

microT-CNN cannot be placed on this axis at all: with no negatives, its evaluation has no
FPR, so "0.510 of interactions" names no point on any of these curves.

### The reason the TarBase arm looked flat: its coordinates are wrong

This supersedes the earlier reading of this benchmark. The first version of `src/viral/`
concluded that MRESeeker was weak on viral CDS sites and that curation explained the gap.
Going upstream to the authors' own chimeric reads shows the gap was not about curation,
and not about viruses. It was a coordinate defect in TarBase v9.

`tarbase_vs_hyb.py` makes the comparison under the tightest possible control: **every**
TarBase KSHV chimeric row comes from one publication, PMID 29386283 (Gay 2018), cell line
TIVE-LTC — which *is* GEO GSE101978, the nine libraries `hyb_sites.py` parses. Same reads,
same cells, two renderings.

| question | answer |
| --- | --- |
| do they agree on the interactions? | **yes** — 86.3% of TarBase's (miRNA, gene) pairs and 92.9% of its genes are in the hybrid tables |
| do they agree on the site position? | **no** — on pairs both list, 6.8% of TarBase MREs are within 50 nt of a chimeric footprint; median distance **16.9 kb**, 90th pct 99 kb |
| do they agree on the region? | **no** — TarBase reads 59 : 1 CDS-to-3'UTR on those pairs, the reads underneath 2.7 : 1 |

TarBase finds the right gene and then places the binding site somewhere else inside it.
The coordinates are real genomic positions — `gates.gene_containment` passes 8412/8412 —
they are just not where the reads are. A 50-nt window centred 17 kb from the actual site
is not a binding site, so a benchmark built on those coordinates measures nothing, and
that is precisely what it measured: canonical-site rate 0.028 (the shuffled-miRNA
background) and twin AUC 0.530 (chance).

**Why the read-anchored placement is the one to believe**, with no model score involved:

| | TarBase export | hybrid, read-anchored |
| --- | ---: | ---: |
| canonical seed-site rate | 0.028 | **0.148** |
| enrichment over shuffled miRNAs | ~2× | **9.5×** |
| site located by | TarBase's arithmetic against a reference we do not have | the read's own target half, matched base-for-base to the transcript |

### What MRESeeker actually does on viral miRNAs

Scored on the chimeric reads instead of on TarBase's rendering of them, the model is
strong, and strongest where it should be:

| MRESeeker twin AUC | hyb ≥2 reads | hyb, all | host hyb | microT-CNN curated | TarBase export |
| --- | ---: | ---: | ---: | ---: | ---: |
| all | **0.815** | 0.806 | 0.776 | 0.631 | 0.530 |
| 3'UTR | **0.852** | 0.822 | 0.792 | 0.719 | 0.699 |
| CDS | **0.803** | 0.798 | 0.768 | 0.617 | 0.525 |
| seed-free | **0.779** | 0.773 | 0.721 | 0.598 | — |
| seed-novel | **0.811** | 0.802 | 0.803 | — | 0.530 |

Three things follow, and the first two reverse the earlier conclusions:

1. **There is no viral deficit.** Viral miRNAs (0.806) score *above* human miRNAs from the
   same libraries, same cells, same protocol, same read-support rule (0.776). The question
   this folder was built to ask has a clean answer: the model generalises to virally
   encoded miRNAs.
2. **There is no CDS deficit either.** CDS 0.798 against 3'UTR 0.822 — a real but small
   gap, where TarBase's rendering showed 0.525 against 0.699.
3. **The signal is not seed recall.** Seed-free sites reach 0.773 and seed-novel miRNAs
   0.802; 20 of the 22 KSHV miRNAs are novel to the model's training repertoire, including
   miR-K12-11, whose seed `TAATGCT` is absent from all 985 training seeds despite being the
   textbook miR-155 mimic.

Read-support raises every number slightly (≥2 reads beats all-hybrids on every stratum),
which is the direction a real signal should move when the evidence gets stronger.

Against the competitors, on the primary hybrid set (`kshv_hyb_min2_twin`, ≥2 reads):

| stratum | n pairs | **MRESeeker** | TargetScanCnn | Seed7mer | Random |
| --- | ---: | ---: | ---: | ---: | ---: |
| all | 21 754 | **0.815** [.807,.822] | 0.674 | 0.555 | 0.493 |
| 3'UTR | 5 144 | **0.852** [.837,.865] | 0.688 | 0.570 | 0.481 |
| CDS | 15 188 | **0.803** [.794,.812] | 0.668 | 0.550 | 0.496 |
| seed-free | 18 138 | **0.779** [.771,.788] | 0.614 | 0.497 | 0.495 |
| seed-novel | 20 952 | **0.811** [.803,.818] | 0.670 | 0.553 | 0.492 |
| seed-shared | 802 | **0.923** [.895,.948] | 0.798 | 0.591 | 0.519 |

The margin over TargetScanCnn is 0.14 and it survives every stratification; on the
human-miRNA control from the same libraries it is narrower (0.776 vs 0.684), so the gap is
wider on viral miRNAs than on host ones, not narrower. `Random` sits at 0.49–0.50 with
`twin_p` > 0.05 on all three new twin sets, and `Seed7mer` collapses to 0.497 on seed-free
sites — both floors behave.

## Run order

```bash
bash src/viral/fetch_data.sh                                  # miRBase mature.fa; checks hg38
nohup python3 -u src/viral/fetch_tarbase_viral.py \
      --out data/viral/tarbase_viral_sites.tsv > data/viral/crawl.log 2>&1 &
python3 src/viral/microt_sites.py                             # microT-CNN's own 2789 sites
python3 src/viral/build_windows.py --sites data/viral/microt_sites.tsv \
      --out data/viral/microt_positives.tsv --meta data/viral/microt_meta.tsv
python3 src/viral/make_negatives.py --prefix microt --only twin \
      --positives data/viral/microt_positives.tsv --meta data/viral/microt_meta.tsv
python3 src/viral/build_windows.py                            # -> viral_positives.tsv + viral_meta.tsv
python3 src/viral/make_negatives.py                           # -> viral_{twin,siteswap,provenance}.tsv

# the host control: human miRNA sites from the same two qCLASH studies
python3 src/viral/fetch_tarbase_viral.py --mirna-list src/viral/host_control_mirnas.txt \
      --max-pairs 300 --pubmed 33956915,29386283 \
      --out data/viral/tarbase_host_sites.tsv
python3 src/viral/build_windows.py --sites data/viral/tarbase_host_sites.tsv \
      --pubmed 33956915,29386283 --mirna-prefixes hsa- \
      --out data/viral/host_positives.tsv --meta data/viral/host_meta.tsv
python3 src/viral/make_negatives.py --prefix host --only twin \
      --positives data/viral/host_positives.tsv --meta data/viral/host_meta.tsv

# the hybrid arm: the authors' own chimeric-read calls, upstream of all curation.
# Two read-support tiers out of one parse, plus the host control from the same libraries.
python3 src/viral/hyb_sites.py --hyb 'data/viral/hyb/kshv/*.hyb.txt.gz' \
      --mirna-prefixes kshv- --min-reads 1,2 \
      --out data/viral/kshv_hyb_sites.tsv --host-out data/viral/hosthyb_sites.tsv
for tier in '' _min2; do
  python3 src/viral/build_windows.py --sites data/viral/kshv_hyb_sites$tier.tsv \
        --mirna-prefixes kshv- \
        --out data/viral/kshv_hyb${tier}_positives.tsv \
        --meta data/viral/kshv_hyb${tier}_meta.tsv
  python3 src/viral/make_negatives.py --prefix kshv_hyb$tier --only twin \
        --positives data/viral/kshv_hyb${tier}_positives.tsv \
        --meta data/viral/kshv_hyb${tier}_meta.tsv
done
python3 src/viral/build_windows.py --sites data/viral/hosthyb_sites.tsv \
      --mirna-prefixes hsa- --max-sites 30000 \
      --out data/viral/hosthyb_positives.tsv --meta data/viral/hosthyb_meta.tsv
python3 src/viral/make_negatives.py --prefix hosthyb --only twin \
      --positives data/viral/hosthyb_positives.tsv --meta data/viral/hosthyb_meta.tsv

# the gene-level arm: is this gene a target of this miRNA at all?
python3 src/viral/gene_pairs.py                               # -> data/viral/gene_pairs.tsv
python3 src/viral/eval_transcript.py build                    # -> data/viral/genelevel.tsv

/mnt/raid1/rafail/envs/mirbench/bin/python src/viral/eval_viral.py predict \
      TargetScanCnn_McGeary2019 Seed7mer Random
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 \
      src/viral/eval_viral.py predict MRESeeker
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 \
      src/viral/eval_viral.py score                           # -> results/viral_evaluation.csv
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 \
      src/viral/eval_transcript.py score                      # -> results/viral_genelevel.csv
python3 src/viral/panel_viral.py                              # -> results/figures/panel_viral.*
```

| script | question it answers | output |
| --- | --- | --- |
| `fetch_data.sh` | — (inputs) | `data/viral/ref/mature.fa` |
| `tarbase_api.py` | — (cached REST client) | `data/viral/cache/` |
| `fetch_tarbase_viral.py` | which human sites do EBV/KSHV miRNAs bind, and on what evidence? | `data/viral/tarbase_viral_sites.tsv` |
| `genome.py`, `sites.py` | — (stdlib faidx; canonical seed-site rules) | — |
| `gates.py` | are the coordinates and the miRNA↔site assignment trustworthy? | printed gates |
| `build_windows.py` | 50-nt windows in the repo's eval schema | `viral_positives.tsv`, `viral_meta.tsv` |
| `make_negatives.py` | what should the positives be compared against? | `viral_{twin,siteswap,provenance}.tsv` |
| `host_control_mirnas.txt` | — (the 22 human miRNAs of the control arm) | — |
| `transcripts.py` | — (GENCODE transcript models: transcript↔genome, region labels, 3'UTR spans) | `data/viral/ref/transcripts_*.pkl` |
| `hyb_sites.py` | what do the authors' own chimeric reads say, before any curation? | `kshv_hyb_sites{,_min2}.tsv`, `hosthyb_sites.tsv` |
| `gene_pairs.py` | which (viral miRNA, gene) pairs are attested at all? | `data/viral/gene_pairs.tsv` |
| `eval_transcript.py` | given a gene, is it a target of this miRNA? | `data/viral/genelevel.tsv`, `results/viral_genelevel.csv` |
| `tarbase_vs_hyb.py` | does TarBase put the MRE where the reads are? | printed diagnostic |
| `eval_viral.py` | how well does MRESeeker do, against whom, on which stratum? | `results/viral_evaluation.csv` |
| `panel_viral.py` | the figure | `results/figures/panel_viral.*` |

## The evaluation sets

| set | negative | what it measures |
| --- | --- | --- |
| **twin** (primary) | same window, a different viral miRNA never seen binding that gene | miRNA-specific signal only — every site property is constant within a pair, so `twin_auc` is uncontaminated |
| **siteswap** | same viral miRNA, a human AGO2-bound window from the Manakov pool | comparable to the eight-set README panel — but see below |
| **provenance** (control) | siteswap with the miRNA randomised on *both* classes | the floor `siteswap` must beat: viral windows are cut from TarBase coordinates, Manakov windows were anchored by HybriDetector on a read, so a model can separate them on style alone |

Read a `siteswap` AUROC only against the same predictor's `provenance` AUROC.

### The host control

`host_twin` is the twin set built the same way from **human** miRNA sites in the *same two
qCLASH studies* (PMID 33956915 Ungerleider 2021, PMID 29386283 Gay 2018), restricted to
those PMIDs so the libraries, the processing and the MRE definition all match. It answers
the question the viral numbers cannot answer alone:

- viral twin AUC flat, host twin AUC high → the model fails on **viral miRNAs**;
- both flat → the model fails on **TarBase qCLASH MREs**, viral or not, and the viral
  result says nothing specific about viruses.

Without this arm the headline is uninterpretable, so treat it as part of the benchmark
rather than an extra.

### The hybrid arm: the same evidence, before anyone curated it

`kshv_hyb_twin` and `kshv_hyb_min2_twin` are built from the **authors' own chimeric-read
calls** (GEO GSE101978, Gay et al. 2018) rather than from TarBase's export of them. Same
experiment, three steps earlier in the pipeline. `hyb_sites.py` converts the `.hyb` tables
to the same site schema `build_windows.py` already reads, so nothing downstream changes.

That matters because the curation axis was previously two points and a host control. It is
now a ladder, and the rungs differ only in how hard the filtering was:

| site set | sites | CDS : 3'UTR | canonical-site rate | enrichment over shuffled |
| --- | ---: | ---: | ---: | ---: |
| `microt_twin` (Hyb + RNAup) | 2 747 | 6.3 : 1 | 0.083 | — |
| `viral_twin` (TarBase export) | 8 411 | 34.6 : 1 | 0.028 | ~2× |
| `kshv_hyb_min2` (≥2 reads) | 10 880 | 3.0 : 1 | 0.166 | **11.4×** |
| `kshv_hyb` (every hybrid) | 26 526 | 2.3 : 1 | 0.148 | **9.5×** |
| `hosthyb` (human miRNAs, same libraries) | 29 770 | 1.8 : 1 | 0.222 | **14.2×** |

Two things in that table are worth saying out loud. **TarBase's export is the outlier, not
the raw data**: at 35:1 CDS-to-3'UTR and a canonical-site rate of 0.028 — the
shuffled-miRNA background — it looks nothing like the hybrid tables it was derived from,
which sit at 2–3:1 and 0.15. And the hybrid sites pass the pairing gate by a wide margin
(9.5–14.2× enrichment) where the TarBase viral set barely clears it. Whatever filtering
produced the TarBase viral rows removed most of the 3'UTR sites and most of the canonical
pairing along with them.

`hosthyb` is subsampled to 30 000 sites (`build_windows.py --max-sites`, seed 0): the same
libraries yield 754 477 human sites against 28 911 viral ones, and a control 26× the size
of the arm it controls costs hours of competitor runtime for no extra resolution.

**The knockout control.** Three of the nine libraries carry a KSHV mutant lacking
miR-K12-11/11*. Its hybrids must vanish there and nowhere else, and they do:

| | UI | WT | D11 |
| --- | ---: | ---: | ---: |
| `kshv-miR-K12-11-3p` | 16 | 6 481 | **10** |
| `kshv-miR-K12-3-5p` | 11 | 13 094 | 7 456 |
| `kshv-miR-K12-4-3p` | 15 | 10 967 | 3 868 |

The deleted miRNA drops by 650× while its neighbours stay abundant. No shuffle or twin
control can establish that the miRNA-to-site assignment is right; a deletion mutant can,
and `hyb_sites.py` prints this table and fails loudly if it inverts.

### The gene-level arm: is this gene a target at all?

`eval_transcript.py` asks the question most published viral-miRNA evidence actually
supports, and that none of the site-level sets can: given a gene and a miRNA, do they
interact? The pair's score is the **best 50-nt window of its 3'UTR**. Positives are the
attested (miRNA, gene) pairs from `gene_pairs.py`, best-attested first, capped at 40 per
miRNA.

The negatives carry two controls, and the arm is worthless without both.

**3'UTR length.** A maximum over *N* windows grows with *N*, so unmatched negatives turn
the task into a 3'UTR-length detector that even a random predictor wins. Each negative is
drawn within 10% of its positive's 3'UTR length; realised medians are 2 458 nt against
2 402 nt, 98 windows against 96. The residual within-set correlation between a pair's
score and its window count is reported (`corr_score_nwindows`, ≈0.41) precisely because it
is large: matching is what stops it becoming a class-level bias, so `Random`'s AUROC is
reported as the check and must be ≈0.5. If it is not, the arm is void, not interesting.

**Expression and AGO accessibility.** Decoys are drawn only from genes that are targets of
*some other* viral miRNA in the same libraries (7 875 of them), not from all 19 467 genes
with a 3'UTR. A gene never hit by any miRNA here may simply not be transcribed in these
cells, and "is this gene expressed" is a far easier question than "does this miRNA bind
it". This is the gene-level analogue of the twin construction: everything about the gene
is held roughly constant and only the miRNA differs. `--decoy-pool all` reverts to the
naive version if you want to measure how much easier it is.

Both controls pass, so the arm reports:

| AUROC | n pairs | **MRESeeker** | TargetScanCnn | Seed7mer | **Random** |
| --- | ---: | ---: | ---: | ---: | ---: |
| all | 4 365 | **0.603** | 0.558 | 0.540 | **0.499** |
| EBV | 2 894 | **0.614** | 0.565 | 0.543 | **0.505** |
| KSHV | 1 471 | **0.580** | 0.544 | 0.534 | **0.487** |

`Random` at 0.4990 is the length-matching gate, and it passes, so the arm is valid rather
than void. Average precision tracks AUROC (0.633 / 0.557 / 0.523 / 0.499 at a 50% positive
rate). The ordering is the same as at site level and MRESeeker again leads, but every
number is far lower, and that is the honest reading of the task: asking "is this gene a
target" from the best window of a 3'UTR throws away the one thing the model is good at,
which is saying *where*. The gene-level question is also where the attested pairs are
weakest — `gene_pairs.py` positives come from author-called tables with no coordinates, so
a pair can be real while no 3'UTR window carries the site at all, since roughly three
quarters of the hybrid footprints are outside the 3'UTR. Read this arm as coverage of
non-site-level evidence, not as the headline.

## Things that will bite you

**TarBase v9's viral MRE coordinates do not point at the reads.** This is the big one, and
it cost this folder a wrong headline. Its *interactions* are good — 86% of its KSHV
(miRNA, gene) pairs are in the source hybrid tables — but its *site positions* are not:
on pairs both sources list, only 6.8% fall within 50 nt of a chimeric footprint of that
miRNA in that gene, with a median miss of 16.9 kb. The coordinates are genuine genomic
positions inside the correct gene, so `gene_containment` passes 8412/8412 and cannot catch
this; what catches it is comparing against the reads (`tarbase_vs_hyb.py`). Any
window-level benchmark built on them measures noise, and will look like a model failure.
Use TarBase for interactions, the `.hyb` tables for coordinates.

**Gene containment is a weak gate; it cannot see a 17 kb error.** It asks only whether the
MRE lies inside its gene's GENCODE span, and genes are large. It is still worth running —
it catches a wrong assembly, chromosome naming or coordinate base — but passing it does
not mean the coordinates are right. The checks that actually caught the problem were the
canonical-site rate against the shuffled background (0.028 vs 0.015 — barely above it) and
the direct read comparison.

**TarBase spells the viral chimeric method `qCLASH`, not `CLASH`.** A census over eight
viral miRNAs returned exactly `{PAR-CLIP: 468, qCLASH: 77}`. Filtering on `"CLASH"` — which
*is* a valid value of the method field, just not the one used here — yields an empty
primary set with no error. The two qCLASH sources are Ungerleider 2021 (EBV) and Gay 2018
(KSHV): the same studies behind microT-CNN's viral set.

**The API's `species` and `experimentalMethod` filters are silently ignored.** Posting
`["CLASH"]`, `["PAR-CLIP"]` and `["Chimeric fragments"]` returns byte-identical results.
All filtering happens client-side, after `get_interaction_setup`.

**Filter the host control by publication at the setup level.** A human miRNA carries
evidence from dozens of studies, and the site lookup is the expensive call. Without
`--pubmed` only 936 of 18 850 harvested rows (5%) came from the two qCLASH studies, i.e.
95% of the requests were thrown away afterwards by `build_windows.py --pubmed`. Filtering
inside the crawl turns an hour into minutes.

**The paper's own viral set is published; it just is not where you would look.** Its
"Data availability" says only "available in supplementary materials", the GitHub repo
holds example inputs and a runtime benchmark, and the Zenodo deposit is human-only. The
2789 sites with hg38 coordinates are a sheet named `Figure4` inside
`supplementary_data_table_bbae678.xlsx`. Fetch it from Europe PMC: PMC answers a plain GET
with an HTML "Preparing to download" stub from its bot wall, and the publisher CDN wants a
signed query string. No sheet in that workbook carries microT-CNN's per-site *scores*, so a
score-level head-to-head is still impossible -- what is available is the site set.

**Binding-site coordinates exist only at the third level of the crawl.** The bulk CSV
export (`api/get_all_interactions/`) carries neither coordinates nor method; you need
`get_interactions` → `get_interaction_setup` → `get_interaction_site`. That is the whole
reason the crawl takes hours rather than minutes. Every response is cached, so re-running
is free.

**`https://dianalab.e-ce.uth.gr/tarbasev9/` is not reachable from every network.** The
paper's alternate address `http://62.217.122.56` serves the identical API; override with
`TARBASE_BASE`.

**miRNA names come from miRBase, not TarBase's autocomplete.** That endpoint caps every
answer at 20 hits, and recursing over an alphabet to get past the cap is combinatorially
hopeless. miRBase v22.1 — the release TarBase v9.0 annotates against — lists exactly 44
EBV and 25 KSHV mature miRNAs.

**Almost all of TarBase's viral qCLASH sites are in CDS, and they look different from the
3'UTR ones.** Over the 8412 positives: 8176 CDS against 236 3'UTR, and the canonical-site
rate splits with them -- 0.023 in CDS, which is the shuffled-miRNA background, against
0.225 in 3'UTR, which is within reach of Manakov's own 0.367. Any headline number over the
whole set is therefore a number about CDS sites. Report the region strata.

**Do not gate on an absolute seed-site rate.** Manakov's own positives reach only 0.37 in
a 50-nt window (shuffled miRNAs: 0.016). Viral qCLASH sites are far more non-canonical
still, ~0.03 true against ~0.011 shuffled. A 60% floor — which looks reasonable — rejects
a perfectly correct build. `gates.py` therefore tests coordinates by **gene containment**
(hard, against GENCODE) and the pairing by **enrichment over shuffled miRNAs**.

**The `.hyb` reference coordinates are 1-based but no longer correct.** The authors'
hybrid tables place the target half of each chimeric read on a transcript, against an
Ensembl release we no longer have. Base 1 beats base 0 on concordance by 0.398 to 0.003 —
so the convention is settled — but only **37.5%** of target halves sit at the stated
position in GENCODE v47, with offsets scattered well past ±50 nt, because transcript 5'
ends moved between releases. The same halves are findable *somewhere* in the v47
transcript **94.9%** of the time. `hyb_sites.py` therefore re-anchors every site by
searching for the read's own target half and uses the stated coordinate only to break ties
among repeated matches. Trusting the coordinate would have silently thrown away ~60% of
the data and mislocated much of the rest.

**The `.hyb` miRNA names predate the `-5p`/`-3p` convention and carry no accession.** They
read `kshv-miR-K12-12*`, while `build_windows.py` joins miRBase on MIMAT. Do not map them
by name: the legacy `miR-X` / `miR-X*` split does not reliably correspond to `-5p`/`-3p`,
and getting the arm wrong gets the **seed** wrong, which is the quantity the whole
seed-novelty stratification rests on. `hyb_sites.py` resolves them **by sequence** instead,
matching the sequenced miRNA half against miRBase v22.1 matures. The read-id suffix
(`6008_59`) is the number of collapsed identical reads — free read support.

**About 12% of the hybrids' ENSTs have been retired** since the authors' reference. That is
reported as a retention rate rather than absorbed quietly, because a low rate would bias
the site set toward whatever annotation survived.

**VIRmiRNA is gone — do not spend time looking for it.** It is the only resource with
experimentally supported targets for **HCMV, HSV-1 and HIV-1**, so it is the obvious thing
to reach for, and every route is dead: `crdd.osdd.net` (14.139.234.84) and
`bioinfo.imtech.res.in` (14.139.234.92) resolve in DNS and refuse the connection,
`webs.iiitd.edu.in/raghava/virmirna` 404s, the download is a POST to a dead
`download_data.php`, the Internet Archive has the page but not the `vmt.tsv` payload,
Europe PMC mirrors no supplementary file for PMC4224276, and ViRBase v3.0 — which
re-publishes VIRmiRNA — answers 416 or redirect-loops on every path. The gene-level arm
therefore runs on Ungerleider's reachable hybrid tables, which cost it HCMV, HSV-1 and
HIV-1 coverage. **No reachable dataset currently answers whether this model generalises
beyond gammaherpesviruses.**

**Max-over-windows needs length-matched negatives or it is a 3'UTR-length detector.** The
gene-level arm scores every window of a 3'UTR and takes the best, and that maximum grows
with the number of windows. `eval_transcript.py` matches each negative gene's 3'UTR length
to its positive's within 10% (realised: medians 2458 vs 2414 nt) and reports `Random`'s
AUROC as the check. If `Random` is not ≈0.5, the arm's numbers are about length, not
binding, and must be voided rather than published.

**`micro_tscore` is a DIANA-microT prediction, not evidence.** It is carried through the
site table for reference and must never enter site selection, or the benchmark becomes
circular.

## Caveats on the comparison with microT-CNN

- Our positives are **not** their 2789 sites. They re-analysed the raw (q)CLASH libraries
  with Hyb + RNAup (MFE < 0, > 1 chimeric read); we export TarBase's curation of the same
  experiments. Overlapping, not identical.
- Their 0.5 and 0.7 are on *their* score scale. `eval_viral.py` therefore also reports
  recall at each predictor's Youden point and at a matched 10% FPR, both calibrated on
  `manakov_test`, which the viral set never touches.
- PAR-CLIP-derived viral sites (Skalsky 2012, Gottwein 2011, Erhard 2014) dominate TarBase's
  viral content but are not chimera-derived, and MRESeeker is trained on chimeras. They stay
  in the site table flagged `is_chimeric=0` and are excluded from the primary set.
  `build_windows.py --methods other --out <path> --meta <path>` builds that arm's windows;
  running the rest of the pipeline on it means pointing `make_negatives.py --out-dir` at a
  separate directory and `eval_viral.py`'s `D` with it, which is not wired up as a flag.
