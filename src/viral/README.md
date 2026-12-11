# `src/viral/` — data provenance and procedures

Implementation companion to the results, which are in
[`results/viral/README.md`](../../results/viral/README.md). This file documents **where every
dataset came from, what was done to it, and how to regenerate it**.

## 1. Inputs

`fetch_data.sh` obtains or asserts everything; nothing below is committed. Re-running keeps
existing files.

| input | source | obtained | used for |
| --- | --- | --- | --- |
| miRBase v22.1 `mature.fa` | `mirbase.org` | download; asserted ≥60 EBV/KSHV entries | miRNA sequences; the viral name list |
| GRCh38 primary assembly + `.fai` | local | **asserted**, not downloaded (3 GB); `MRESEEKER_HG38` | cutting 50-nt windows |
| GENCODE v47 GTF | local | **asserted**; `GENCODE_GTF` | transcript↔genome liftover, regions, 3'UTRs |
| microT-CNN suppl. table | Europe PMC `PMC11685103` | `supplementaryFiles` zip | the 2 789 published sites |
| KSHV qCLASH `.hyb` ×9 | GEO **GSE101978** | NCBI FTP, ~241 MB | hybrid arm + both controls |
| Ungerleider suppl. | Europe PMC `PMC8130916` | `supplementaryFiles` zip (`ppat.1009217.s015.xlsx`) | gene-level arm |
| data deposit | Zenodo [10.5281/zenodo.25053508](https://doi.org/10.5281/zenodo.25053508) | download, 78 MB, sha256-verified before unpacking; `MRESEEKER_VIRAL_DEPOSIT` for a local copy | the re-centred miRBench splits and the TarBase crawl output, neither of which is publicly fetchable, plus the derived site sets and prediction caches — see `deposit_manifest.txt` |

**Why Europe PMC.** Both workbooks are open access (CC BY), but PMC serves them behind a
JavaScript bot wall returning an HTML "Preparing to download" stub, and the publisher CDNs
require a signed query string. Europe PMC mirrors the same files over a plain `GET`. Verify
these downloads by asserted row counts, never by file size — a stub is a plausible size.

Downloaded data is treated as untrusted: each source gets its own directory under
`data/viral/hyb/`, nothing is executed from inside one, and paths are passed as arguments.

## 2. One schema, one pipeline

All five sources are converted to the same site schema and pass through the same window
cutter, so differences between sets reflect evidence rather than plumbing.

```
mirna_name  mirna_id  gene_name  gene_id  chromosome  mre_start  mre_end  strand
gene_location  transcript_id  regulation  validation  method  method_type  cell_line
tissue  treatment  pubmed_id  year  first_author  mre_id  species  micro_tscore
is_chimeric
```

`build_windows.py` cuts a **50-nt hg38 window** centred on each MRE on the mRNA sense
strand, joins the miRBase sequence, and emits `gene / noncodingRNA / noncodingRNA_fam /
label`. `make_negatives.py` then builds the twin negatives (design and metric:
[results README](../../results/viral/README.md#methods)). Two gates run on every source:

| gate | default | catches |
| --- | --- | --- |
| `--gate-containment` | 0.95 | coordinates outside the labelled gene |
| `--gate-enrichment` | 1.5 | canonical seed-site rate must beat the same windows with *shuffled* miRNAs |

Both are necessary, neither sufficient: the TarBase set passes containment 8 412/8 412 while
its qCLASH coordinates agree with the reads only 6.8% of the time at 50 nt — 5.3× a
within-gene random null, where other renderings of comparable evidence reach 18–61×
(`null_placement.py`). Containment passes *because* the coordinates are transcript offsets
written as genomic: an offset bounded by transcript length necessarily lands inside the
gene. `coordinate_space.py` shows this without reference to any read — 86.7% of those rows
are labelled CDS while falling in a v47 intron, against 0.2% of the PAR-CLIP rows in the
same export.

`micro_tscore` is a DIANA-microT **prediction**, carried for reference only. It must never
enter site selection or the benchmark becomes circular.

## 3. Per-dataset provenance

### 3a. qCLASH chimeric reads → `kshv_hyb_sites.tsv`, `hosthyb_sites.tsv`

**Source.** GSE101978 (Gay 2018, PMID 29386283), TIVE-EX-LTC endothelial cells. Nine
author-processed `.hyb` tables: three uninfected (**UI**), three wild-type KSHV (**WT**),
three ΔmiR-K12-11/11\* mutant (**D11**). Format: 15 tab-separated fields, no header — read
id, chimeric read, folding energy, then five fields per half. The miRNA half is a `MIMAT`
accession, the target half `ENSG_ENST_SYMBOL_biotype`. **Target coordinates are
transcript-relative.**

**Processing.**

1. **Read support** is the read-id suffix (`6008_59` = 59 collapsed identical reads), so
   `--min-reads 1,2` yields two tiers from one parse.
2. **Sequence re-anchoring.** Stated transcript spans match GENCODE v47 only 39.8% of the
   time (the authors' reference predates it; transcript 5' ends moved). The row carries the
   read itself, so the target half is searched for in the v47 transcript — found 94.9% of
   the time — and the site is placed where its own sequence matches, the stated coordinate
   breaking ties among repeats. Trusting the coordinate would discard ~60% of the data and
   mislocate much of the rest.
3. **Sequence-based miRNA naming.** Names are legacy (`kshv-miR-K12-12*`) with no accession.
   The `miR-X`/`miR-X*` split does not map reliably onto `-5p`/`-3p`, and a wrong arm means
   a wrong **seed** — the quantity the seed-novelty strata rest on. Each read's miRNA half is
   matched to miRBase v22.1 matures instead (≥18 nt prefix overlap, ≤1 mismatch).
4. **Liftover** to hg38 via `transcripts.py`, so hybrids flow through the unchanged pipeline.
   ~12% of ENSTs have been retired; retention is reported, not absorbed silently.
5. **Human-miRNA hybrids** are routed to `--host-out`: the host control, from the same reads.

**Gate.** `--gate-anchor` (default 0.80) on the re-anchoring rate, plus the two standard gates.

**Knockout check.** `hyb_sites.py` prints per-library read counts and a PASS/FAIL verdict —
miR-K12-11 must carry ≥10× more reads in WT than D11 while neighbours persist. Observed
6 481 vs 10. It is a printed verdict, not an exit code.

| output | rows |
| --- | ---: |
| `kshv_hyb_sites.tsv` | 28 911 |
| `kshv_hyb_sites_min2.tsv` (≥2 reads) | 11 974 |
| `hosthyb_sites.tsv` | 754 477 → 30 000 via `build_windows.py --max-sites` (seed 0) |

### 3b. microT-CNN's published set → `microt_sites.tsv` (2 789)

The `Figure4` sheet of `supplementary_data_table_bbae678.xlsx` (PMC11685103): the 2 789
EBV/KSHV sites with hg38 coordinates that the paper reports recall on, from 23 viral miRNAs.
Running on this exact set makes the recall comparison share a denominator. The sheet
resolves to 2 242 distinct (miRNA, gene) pairs where the Results text says 2 243; the gap is
unreconciled, so the paper's fractions are quoted over 2 243 rather than recomputed.
**No sheet carries microT-CNN's per-site scores**, so no score-level comparison is possible.
These sites are Hyb + RNAup filtered by the authors — the most-curated point on the axis.

**Region labels are recomputed, not taken from the sheet.** microT-CNN was built on hg38 +
Ensembl v100; everything here is annotated against GENCODE v47. The coordinates themselves
transfer exactly (chromosome 100%, gene containment 100%), so the windows — and therefore
every score — are unaffected, but 10.9% of the sites (289/2 789) fall in sequence that v47
calls intronic where v100 called it CDS. `restratify_v47.py` rewrites `gene_location` in
`microt_meta.tsv` from the v47 GTF so the `region_CDS` / `region_3UTR` strata mean the same
thing across every set in this folder; the pre-v47 labels are kept at
`microt_meta.tsv.preV47`. This moves only which stratum a site is counted in (CDS
2 373 → 2 074 pairs, 3'UTR 374 → 381), never a score. Re-stratification is **not** applied
to `viral_meta.tsv`, where 87.9% of labels would change: those coordinates are in the wrong
space to begin with (see Methods, coordinate provenance, in `results/viral/README.md`), so
relabelling them would dress a
coordinate defect up as an annotation difference.

### 3c. TarBase v9 → `tarbase_viral_sites.tsv` (19 051)

REST API, crawled per miRNA over the EBV/KSHV names in miRBase, responses cached under
`data/viral/cache/` so the crawl is re-runnable offline. Human-target rows are kept (TarBase
also holds mouse MHV68 targets): 10 147 PAR-CLIP and 8 904 qCLASH. The **chimeric filter is
applied later** by `build_windows.py --methods chimeric`, giving the 8 412 scored windows —
only chimeric methods read out a miRNA and its site in one molecule. `--pubmed` and
`--max-pairs` exist to make the *host* crawl affordable.

**Use for interactions, not coordinates** — see results, Methods, coordinate provenance.

### 3d. TarBase host control → `tarbase_host_sites.tsv` (1 820)

22 human miRNAs, chosen as broadly expressed in the relevant cell lines, crawled with
`--pubmed 33956915,29386283`. Superseded by `hosthyb`, which matches on protocol rather than
pooling two studies through curation, and which does not inherit the coordinate defect.
Retained because the pre-hybrid numbers were computed against it.

### 3e. Gene-level pairs → `gene_pairs.tsv` (25 290)

`ppat.1009217.s015.xlsx` (Ungerleider 2021, PMID 33956915): four sheets of (miRNA, gene)
hybrid counts with MFE and expression, **no coordinates**. `SNU719`/`Akata` (EBV) and
`TIVE-LTC` (KSHV) are kept; `HE2.1` (MHV68) is dropped as mouse. With no coordinates there
is no window to score, hence the max-over-3'UTR-windows task in `eval_transcript.py`.

*This is a substitute.* The arm was designed for VIRmiRNA/VIRmiRtar, the only resource
covering HCMV, HSV-1 and HIV-1 — see §6.

### 3f. Scan space for the free-response arm → `froc/<arm>/`

Derived, not downloaded: `froc_scan.py build` takes the `kshv_hyb_min2` positives and
emits the sequence to be scanned, as the **per-gene genomic union** of the relevant
annotation intervals. Two arms:

| arm | scanned | genes | bp | miRNAs | positives |
| --- | --- | ---: | ---: | ---: | ---: |
| `utr3` | 3'UTRs of transcripts with a 3'UTR positive | 1 260 | 2 980 864 | 20 | 2 573 |
| `all` | all exons of transcripts with any positive | 3 460 | 14 398 767 | 21 | 10 880 |

Positive density is ~860 per Mb, because the same sequence is searched once per miRNA.
That is why the operating points are expressed as multiples of the positive count rather
than as false calls per Mb: a single-digit per-Mb budget would permit fewer detections
than there are true sites.

**Read the strict end of that ladder.** The scan is 5 977 100 window x miRNA slots and
only 2 567 are positives (0.043%), so the negative space is ~5.97 M and even a budget of
100x the positive count spends just ~4% of it. Recall at the permissive rungs is
therefore real but operationally useless --- 100xP buys 65% recall at 0.75% precision,
132 false calls per site recovered --- and it is bounded there by the call-rate ceiling
rather than by the budget. Precision and false-calls-per-hit are reported next to recall
so no rung can be quoted without its cost.

The seed baseline is **Seed6mer**, implemented locally in `eval_viral.predict` and
identical to the rule in `froc_scan.py`: occurrences of the reverse complement of miRNA
nt 2-7. It replaced miRBench's `Seed7mer` across every arm, which also removes the py3.8
environment from the seed baseline's critical path. The superseded `pred_Seed7mer_*.npy`
arrays are kept at `data/viral/retired_seed7mer/` rather than deleted, so the previous
column is recomputable without re-running miRBench.

All four predictors are scored over the full space. `predict` is the cost: MRESeeker runs
at ~2 700 rows/s (~40 min) and TargetScanCnn at ~145 rows/s (~11.5 h, measured 142-147
across runs), so the two are launched separately and `score` picks up whichever score
arrays exist. Results and reading guidance: `results/viral/README.md` §R4.

Only 2 567 of the 2 573 `utr3` positives land on a scanned window; the 6 that do not sit
outside the merged 3'UTR union of the transcripts kept, and are excluded rather than
counted as misses. The union is per gene because overlapping transcript UTRs re-cover the
same bases (~19% of the per-transcript 3'UTR total), which would otherwise double-count
both positives and false-call opportunity.

### 3g. Spliced-window counterfactuals → `*_spliced_positives.tsv`

`build_windows.py` cuts 50 nt from genomic hg38 around the MRE midpoint, so a site within
25 nt of an exon boundary gets a window carrying intronic bases absent from the mature
mRNA. Measured against each site's own `transcript_id`, fully-exonic windows are 78.2% of
`kshv_hyb_min2`, 80.5% of `kshv_hyb`, 81.2% of `hosthyb` and 73.2% of `microt`.

`spliced_windows.py` builds the counterfactual **in parallel, never replacing** the primary
sets: it rewrites only the `gene` column of an existing positives table, taking the same
50 nt from the spliced transcript. miRNA, family, label and every meta column carry through
untouched, so each spliced set is row-matched to a subset of its genomic parent and the
comparison isolates the window sequence.

| set | placed in spliced space | dropped (intronic midpoint / off-end) | windows that changed |
| --- | ---: | ---: | ---: |
| `microt` | 2 399 / 2 747 (87.3%) | 300 (+48 retired transcript) | 392 (16.3%) |
| `kshv_hyb` | 24 237 / 26 526 (91.4%) | 2 289 | 2 673 (11.0%) |
| `kshv_hyb_min2` | 9 867 / 10 880 (90.7%) | 1 013 | 1 260 (12.8%) |
| `hosthyb` | 27 354 / 29 770 (91.9%) | 2 416 | 2 941 (10.8%) |

Rows that cannot be placed are **dropped, not padded or back-filled**: an intronic midpoint
has no transcript position at all, and a window running off a transcript end would have to
invent sequence. `src_row` records each kept row's index in the genomic table, which is what
lets the paired comparison restrict the genomic set to the same rows rather than compare
against a different row population -- the distinction that turns out to carry the entire
apparent effect (`results/viral/README.md` §R5).

**The gate that makes this trustworthy:** where a genomic window is *already* fully exonic,
the spliced cut must reproduce it byte for byte. The two paths share no code -- one fetches
one interval and reverse complements, the other walks exons in transcript order -- so
agreement is a real check on the strand convention and the centre offset. It is asserted on
every such row and the script aborts on a single mismatch; all 56 000 pass.

The TarBase-derived sets (`viral_*`, `host_twin`) deliberately get **no** spliced twin:
their coordinates are in the wrong space to begin with (results, Methods, coordinate
provenance), so splicing them would lift a
broken coordinate into a cleaner space and report the result as an improvement.

### 3h. 550-nt context for the `ctxFar` arm → `ctx550/<set>.tsv.gz`

`ctx_eval.py build` cuts 550 nt per row so the context model can be scored on the same
twin sets. The 50-nt window sits at offset 250 on both strands, and the build **asserts**
`gene_ctx[250:300] == gene` on every row: the twin set on disk carries no coordinates, so
the context is cut from `*_positives.tsv` / `*_meta.tsv` through the same
`twin_negatives` assignment that wrote the set, and this is what proves that re-derivation
rather than assuming it. It also catches the convention errors -- the site tables spell
strand `Minus`, not `-`, and cutting the plus strand for every TarBase row aborted on the
first row rather than producing a plausible AUROC.

Genomic sets get genomic context (same cutter, same strand convention as the 50-mers, so
it carries introns and junctions exactly as they do); the `*_spliced` sets get spliced
context, which needs 275 nt of transcript on each side and therefore drops rows:

| set | context | pairs kept | dropped |
| --- | --- | ---: | ---: |
| `viral_twin`, `host_twin`, `microt_twin` | genomic | 8 411 / 1 409 / 2 747 | 0 |
| `kshv_hyb_twin`, `kshv_hyb_min2_twin`, `hosthyb_twin` | genomic | 26 510 / 10 877 / 29 770 | 0 |
| `microt_spliced_twin` | spliced | 1 684 / 2 399 (70.2%) | 715 |
| `kshv_hyb_spliced_twin` | spliced | 19 864 / 24 230 (82.0%) | 4 366 |
| `kshv_hyb_min2_spliced_twin` | spliced | 8 152 / 9 862 (82.7%) | 1 710 |
| `hosthyb_spliced_twin` | spliced | 23 171 / 27 354 (84.7%) | 4 183 |

Drops are **in pairs**, never singly: the sets are read back positionally as
`[positives; negatives]`, so dropping one member would re-pair every later positive with
someone else's twin. The `row` column indexes `eval_viral.load(set)`, which is what lets
the other predictors' cached arrays be restricted to exactly these rows -- every
comparison in `results/viral_ctx550.csv` is paired on identical rows.

**`ctxFar` is not this repository's model.** It is the context arm from the main
checkout's `src/utr_context/`: anchored readout over the labelled 50-nt window plus a
kernel context branch allowed to read only sequence beyond ±120 nt
(`readout=anchored win_len=50 ctx_mode=kernel ctx_heads=4 ctx_min_d=120`, 550-nt input,
val AUROC 0.892). Its checkpoint and its model code live outside this tree and are
addressed by `MRESEEKER_CTXFAR`, `MRESEEKER_CTX_CODE` and `MRESEEKER_CTX_CALIB`; both
paths and the checkpoint's own `model_args` are printed on every run, so what was scored
is on the record. This folder's own `cnn_branches_mreseeker.py` predates the context
branch and cannot load it.

Two caveats belong next to any number from this arm. It was trained **only on 3'UTR rows**
(windows `build_utr.py` placed in the 3'UTR of a MANE-Select transcript, with spliced-UTR
context), and viral qCLASH sites here are roughly 25:1 CDS -- so `region_3UTR` is the only
in-domain stratum and the `all` row describes out-of-domain behaviour. And its operating
points are calibrated on `manakov_test` in its own 550-nt format, not on the 50-nt
subsample the other predictors use: same held-out human data, a different view of it. The
`calibration` column in the output names which, rather than letting the thresholds look
interchangeable.

## 4. Scripts

| script | role | output |
| --- | --- | --- |
| `fetch_data.sh` | inputs; fetches and verifies the data deposit | `data/viral/ref/`, `data/viral/hyb/`, `data/mirbench_orig/` |
| `deposit_manifest.txt` | what the Zenodo deposit contains, by tier (not a script) | — |
| `tarbase_api.py`, `fetch_tarbase_viral.py` | cached TarBase REST crawl | `tarbase_viral_sites.tsv` |
| `microt_sites.py` | microT-CNN's published sites | `microt_sites.tsv` |
| `hyb_sites.py` | `.hyb` → site schema; read support; re-anchoring; knockout check | `kshv_hyb_sites*.tsv`, `hosthyb_sites.tsv` |
| `gene_pairs.py` | attested (miRNA, gene) pairs | `gene_pairs.tsv` |
| `transcripts.py` | GENCODE v47 models (387 944 transcripts, cached): liftover, regions, 3'UTRs | `ref/transcripts_*.pkl` |
| `genome.py`, `sites.py` | stdlib faidx; canonical seed-site rules (8mer/7mer-m8/7mer-A1/6mer) | — |
| `gates.py` | containment + seed-enrichment gates | printed |
| `build_windows.py` | the single window cutter | `*_positives.tsv`, `*_meta.tsv` |
| `spliced_windows.py` | spliced-window counterfactual sets (§3g) | `*_spliced_positives.tsv`, `*_spliced_meta.tsv` |
| `make_negatives.py` | twin / siteswap / provenance negatives | `*_twin.tsv` etc. + `*_strata.tsv{,.sha256}` |
| `cachekey.py` | content fingerprints: what a cached array is allowed to be read against | `*.sha256` sidecars |
| `eval_viral.py` | predict + score, all site sets | `results/viral_evaluation.csv` |
| `eval_transcript.py` | gene-level arm | `results/viral_genelevel.csv` |
| `ctx_eval.py` | the 550-nt context model `ctxFar`: `build`/`predict`/`score` on the twin sets, `froc --spliced` on the scan | `results/viral_ctx550.csv`, `froc/utr3/scores_ctxFar_spliced.npy` |
| `microt_recall.py` | interaction-level recall + matched-FPR sweep | `results/viral_microt_*.csv` |
| `tarbase_vs_hyb.py` | TarBase vs reads diagnostic | printed |
| `null_placement.py` | do stated coordinates beat a within-gene random null? (`--test` runs its unit tests) | printed |
| `coordinate_space.py` | are TarBase's coordinates genomic, or transcript offsets written as genomic? (`--test`) | printed |
| `restratify_v47.py` | recompute `gene_location` from the v47 GTF (`--dry-run` to preview) | rewrites a `*_meta.tsv`, backup `.preV47` |
| `froc_scan.py` | scan whole 3'UTRs/transcripts; free-response recall at a matched false-call budget | `results/viral_froc_*.csv` |
| `panel_viral.py` | figure | `results/figures/panel_viral.*` |
| `check_expected.py` | regression test on every published number | `OK` / `FAIL` |

**Cached arrays and their fingerprints.** Predictions (`data/viral/pred_*.npy`), the FROC
scan's scores and the stratum sidecars are aligned to their tables by **row position
alone**, so a cache can outlive a rebuild that reorders rows and then be read against the
wrong ones. Row count does not catch it: rebuilding the microT, host and viral sets from a
corrected input left 20 of 24 cached arrays at exactly their old length with a different
row order. Every cached artefact therefore carries an `X.sha256` sidecar fingerprinting
the rows it was computed from (`cachekey.py`), `predict` rescores anything that does not
match, and `score` refuses it rather than reporting it. Arrays written before the
fingerprints existed read as *unkeyed* and are also refused; `eval_viral.py adopt` and
`froc_scan.py adopt --arm utr3` key them in place, which asserts -- and cannot check --
that they were computed from the sets now on disk, so they are a deliberate step and never
a fallback. Adopting is only sound when a rebuild has been shown to reproduce the inputs;
otherwise delete the arrays and re-run `predict` (~11.5 h for the FROC arm, which is the
only reason `adopt` exists). `--dry-run` reports without writing.

## 5. Build order

```bash
bash src/viral/fetch_data.sh

# microT-CNN's own set
python3 src/viral/microt_sites.py
python3 src/viral/build_windows.py --sites data/viral/microt_sites.tsv \
      --out data/viral/microt_positives.tsv --meta data/viral/microt_meta.tsv
# microT-CNN's labels come from Ensembl v100; restratify onto v47 so every set is
# stratified on one annotation. Must run BEFORE make_negatives, which writes the
# row-aligned strata sidecar, and before spliced_windows.py, which inherits meta.
# It rewrites only gene_location: *_twin.tsv must come out byte-identical.
python3 src/viral/restratify_v47.py --meta data/viral/microt_meta.tsv
python3 src/viral/make_negatives.py --prefix microt --only twin \
      --positives data/viral/microt_positives.tsv --meta data/viral/microt_meta.tsv

# TarBase arm (hours; every response cached)
nohup python3 -u src/viral/fetch_tarbase_viral.py \
      --out data/viral/tarbase_viral_sites.tsv > data/viral/crawl.log 2>&1 &
python3 src/viral/build_windows.py
python3 src/viral/make_negatives.py

# TarBase host control
python3 src/viral/fetch_tarbase_viral.py --mirna-list src/viral/host_control_mirnas.txt \
      --max-pairs 300 --pubmed 33956915,29386283 --out data/viral/tarbase_host_sites.tsv
python3 src/viral/build_windows.py --sites data/viral/tarbase_host_sites.tsv \
      --pubmed 33956915,29386283 --mirna-prefixes hsa- \
      --out data/viral/host_positives.tsv --meta data/viral/host_meta.tsv
python3 src/viral/make_negatives.py --prefix host --only twin \
      --positives data/viral/host_positives.tsv --meta data/viral/host_meta.tsv

# hybrid arm: two read-support tiers and the host control from one parse
python3 src/viral/hyb_sites.py --hyb 'data/viral/hyb/kshv/*.hyb.txt.gz' \
      --mirna-prefixes kshv- --min-reads 1,2 \
      --out data/viral/kshv_hyb_sites.tsv --host-out data/viral/hosthyb_sites.tsv
for tier in '' _min2; do
  python3 src/viral/build_windows.py --sites data/viral/kshv_hyb_sites$tier.tsv \
        --mirna-prefixes kshv- --out data/viral/kshv_hyb${tier}_positives.tsv \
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

# gene-level arm
python3 src/viral/gene_pairs.py
python3 src/viral/eval_transcript.py build

# predict and score
/mnt/raid1/rafail/envs/mirbench/bin/python src/viral/eval_viral.py predict \
      TargetScanCnn_McGeary2019 Random        # Seed6mer/MRESeeker run under pixi
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 \
      src/viral/eval_viral.py predict MRESeeker
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 src/viral/eval_viral.py score
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 src/viral/eval_transcript.py score
python3 src/viral/microt_recall.py

# the 550-nt context model, on the same twin sets (needs the main checkout: see 3h)
PX="pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3"
$PX src/viral/ctx_eval.py build        # asserts gene_ctx[250:300] == gene on every row
$PX src/viral/ctx_eval.py predict      # GPU if available
$PX src/viral/ctx_eval.py score
# and in the free-response scan, with context from the mature transcript (~35 min, GPU);
# froc_scan.py score/ladder then pick scores_ctxFar_spliced.npy up by glob
$PX src/viral/ctx_eval.py froc --arm utr3 --spliced
$PX src/viral/froc_scan.py score --arm utr3
$PX src/viral/froc_scan.py ladder --arm utr3

python3 src/viral/panel_viral.py
python3 src/viral/tarbase_vs_hyb.py              # coordinate-agreement diagnostic
python3 src/viral/null_placement.py --test       # unit tests for the null
python3 src/viral/null_placement.py              # agreement vs within-gene null
python3 src/viral/coordinate_space.py --test     # unit tests
python3 src/viral/coordinate_space.py            # coordinate-space check, reads not needed
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 src/viral/check_expected.py
```

Re-running `score` after an `adopt` must reproduce the published CSVs byte for byte; that
is the check that the adoption was sound, and it is how the fingerprints were introduced
without re-paying for prediction.

`data/viral/` is gitignored throughout: every table is regenerable from §1.

## 6. Implementation notes

Non-obvious behaviours, recorded so they are not rediscovered.

**TarBase access.** Binding-site coordinates exist only at the third level of the crawl
(`get_interactions` → `get_interaction_setup` → `get_interaction_site`); the bulk CSV export
carries neither coordinates nor method, which is why the crawl takes hours. The API's
`species` and `experimentalMethod` filters are **silently ignored** — all filtering is
client-side. The viral chimeric method is spelled `qCLASH`, not `CLASH`; filtering on
`"CLASH"` yields an empty set with no error. `https://dianalab.e-ce.uth.gr/tarbasev9/` is not
reachable from every network — `TARBASE_BASE` overrides it. miRNA names come from miRBase
(44 EBV, 25 KSHV matures), not TarBase's autocomplete, which caps answers at 20 hits.
Filter the host crawl by `--pubmed` at setup level: without it only 936 of 18 850 rows (5%)
came from the two relevant studies.

**Do not gate on an absolute seed-site rate.** Manakov's own positives reach only 0.37 in a
50-nt window (shuffled: 0.016); viral qCLASH sites are far more non-canonical still. A 60%
floor would reject a correct build. Hence containment + enrichment-over-shuffled instead.

**Gene containment cannot see a 17 kb error** — it asks only whether the MRE is inside the
gene's GENCODE span, and genes are large. It still catches a wrong assembly, chromosome
naming or coordinate base.

**`.hyb` coordinates are 1-based** (base 1 beats base 0 on concordance 0.398 vs 0.003) but no
longer correct against v47 — hence re-anchoring (§3a).

**Max-over-windows needs length-matched negatives** or the gene-level arm becomes a
3'UTR-length detector. `Random`'s AUROC is the published check; if it is not ≈0.5 the arm is
void rather than interesting.

**VIRmiRNA is unreachable — do not re-search it.** It is the only resource with
experimentally supported HCMV, HSV-1 and HIV-1 targets. `crdd.osdd.net` (14.139.234.84) and
`bioinfo.imtech.res.in` (14.139.234.92) resolve but refuse connections;
`webs.iiitd.edu.in/raghava/virmirna` 404s; the download is a POST to a dead
`download_data.php`; the Internet Archive holds the page but not the `vmt.tsv` payload;
Europe PMC mirrors no supplementary file for PMC4224276; ViRBase v3.0, which republishes it,
answers 416 or redirect-loops. The gene-level arm therefore runs on Ungerleider's tables and
loses HCMV/HSV-1/HIV-1 coverage.

**PAR-CLIP viral sites** (Skalsky 2012, Gottwein 2011, Erhard 2014) dominate TarBase's viral
content but are not chimera-derived, while MRESeeker is trained on chimeras. They remain in
the site table flagged `is_chimeric=0` and are excluded from the primary set.
`build_windows.py --methods other` builds that arm's windows; running the rest of the
pipeline on it requires pointing `make_negatives.py --out-dir` and `eval_viral.py`'s `D` at a
separate directory, which is not wired up as a flag.

**`transcripts.py` pickle identity.** Its `__main__` block imports through the module's real
name, so a cache written by running the file directly stays loadable when another script
imports it.
