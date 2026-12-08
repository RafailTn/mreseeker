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

### Curation, not the virus

| MRESeeker twin AUC | viral, curated | viral, raw | host, raw |
| --- | ---: | ---: | ---: |
| all | 0.631 | 0.530 | 0.549 |
| 3'UTR | 0.719 | 0.699 | 0.520 (n=25) |
| CDS | 0.617 | 0.525 | 0.550 |

"Raw" is the unfiltered qCLASH export from TarBase v9 (8412 sites, 53 miRNAs); "curated" is
microT-CNN's Hyb+RNAup filtering of the same experiments; "host" is human miRNAs from the
same two qCLASH libraries (PMID 33956915, 29386283), built identically.

Read across: **3'UTR sites survive curation almost unchanged (0.72 vs 0.70) while CDS sites
collapse without it (0.62 vs 0.53)**, and the host arm shows the raw-CDS weakness is not
about viral miRNAs at all -- human miRNAs from the same libraries score the same 0.55. The
canonical-site rate tracks this: 0.083 over the curated set against 0.028 over the raw
export (shuffled-miRNA background 0.015). The raw CDS fraction is largely non-functional
crosslinks, and the right conclusion about MRESeeker and viral miRNAs is the curated one.

Caveat: the host 3'UTR arm has only 25 positives and is uninformative, so the 3'UTR
comparison has no matched host control.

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

/mnt/raid1/rafail/envs/mirbench/bin/python src/viral/eval_viral.py predict \
      TargetScanCnn_McGeary2019 Seed7mer Random
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 \
      src/viral/eval_viral.py predict MRESeeker
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 \
      src/viral/eval_viral.py score                           # -> results/viral_evaluation.csv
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
| `eval_viral.py` | how well does MRESeeker do, against whom, on which stratum? | `results/viral_evaluation.csv` |
| `panel_viral.py` | the figure | `results/figures/panel_viral.*` |

## The three evaluation sets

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

## Things that will bite you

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
