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
| TargetScan 7 scripts + parameters | `targetscan.org` Release 8.0 download paths | download ×2, pinned by sha256; asserted 16 384 seed regions | the `TargetScan7ctx` competitor (§3j) |
| TargetScan 84-species 3'UTR alignment + BL/PCT scripts | `targetscan.org` Release 8.0 download paths | download ×2, pinned by sha256; asserted 84 species and 10 bin trees; **opt-in, 7.3 GB** | the `TargetScanS_Custom` competitor (§3k) |
| microT-CNN suppl. table | Europe PMC `PMC11685103` | `supplementaryFiles` zip | the 2 789 published sites |
| KSHV qCLASH `.hyb` ×9 | GEO **GSE101978** | NCBI FTP, ~241 MB | hybrid arm + both controls |
| Ungerleider suppl. | Europe PMC `PMC8130916` | `supplementaryFiles` zip (`ppat.1009217.s015.xlsx`) | gene-level arm |
| EBV CLASH reads ×6 | SRA, under GEO **GSE147228** | **not fetched** by `fetch_data.sh`: 22 GB, and the arm it feeds needs ~7 h of pipeline (§3i). Its outputs are deposited instead (§3i) | the EBV window-level arm + its host control |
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

**Provenance and the knockout check are per dataset.** `--study` picks the publication and
cell line written onto every site (`gay2018`, `ungerleider2021-snu719`,
`ungerleider2021-akata`); the default keeps the KSHV outputs as committed. `--ko-groups`
names the library groups read out of the file names, and `--ko-groups ''` skips the
knockout check for a dataset that has no knockout arm — EBV CLASH has none, so reporting a
FAIL there would be reporting a check it cannot pass. With no groups, each file is its own
library, so `n_libraries` still counts the libraries a site was seen in.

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
arrays exist. Results and reading guidance: `results/viral/README.md` §R1b.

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

### 3h. Frozen-backbone probes and KSHV→EBV transfer → `results/viral_probe.csv`

Every other arm here scores the shipped checkpoint zero-shot. `finetune.py` asks the one
question that needs viral supervision to answer: **is there headroom?** It freezes the 2D
pairing CNN, discards only its classifier head, and fits a new readout of the 128-d
sequence-branch embedding — a linear one (≈129 weights) and, as a capacity check, a 64-unit
MLP matching the shipped head's width. `embed` caches the embedding and the shipped logit
per set, keyed by `cachekey.py`; the logit is asserted to reproduce
`pred_MRESeeker_<set>.npy` to < 1e-4 (observed 1.0e-7), so the probe is demonstrably reading
the published model's own penultimate layer.

Full fine-tuning is deliberately **not** done. 573 722 parameters over 21 754 rows is 26
parameters per row, and on a twin set a fine-tuned model is partly scored on how well it
reproduces the decoy sampler — the label is "which of these two viral miRNAs was observed on
this window", and decoys are frequency-matched viral miRNAs never seen on that gene. 128
frozen features and one fitted hyperplane have no capacity to memorise that library
structure.

Three design points carry the arm:

* **Platt/isotonic recalibration is a provable no-op.** Twin AUC is a within-pair rank
  comparison, so any monotone rescaling leaves it bit-identical; the run asserts this after
  an affine logit rescale rather than claiming it. The weakest intervention that *can* move
  a rank metric is a new readout direction, which is what is fitted.
* **Folds are `GroupKFold` over pairs, grouped by gene.** Both twin halves must stay in one
  fold — the metric compares them directly, so training on one member moves the very
  comparison being scored. Gene grouping is strictly stronger, since windows of one gene
  overlap. C is chosen by inner gene-disjoint 3-fold inside each training split only.
* **The permutation control must flip *exactly* half the pairs.** Flipping each pair with
  probability ½ leaves an O(n^−1/2) residual *along the true direction*, and twin AUC is
  scale-free, so a residual of any magnitude still ranks correctly — that control scores
  0.550 and reads as leakage. Exact balance cancels the true direction algebraically and
  gives 0.502 (p = 0.74).

| experiment | set | n pairs | zero-shot | frozen linear | frozen MLP |
| --- | --- | ---: | ---: | ---: | ---: |
| probe on KSHV, gene-disjoint OOF | `kshv_hyb_min2_twin` | 10 877 | **0.8148** | 0.8136 | 0.8139 |
| KSHV → EBV | `viral_twin` (EBV) | 7 062 | 0.5275 | 0.5268 | 0.5276 |
| KSHV → EBV, genes unseen in training | `viral_twin` (EBV) | 4 544 | 0.5335 | 0.5315 | 0.5337 |
| KSHV → EBV | `microt_twin` (EBV) | 1 640 | 0.6256 | 0.6256 | 0.6262 |
| KSHV → EBV, genes unseen in training | `microt_twin` (EBV) | 1 110 | 0.6396 | 0.6414 | 0.6396 |
| **EBV → EBV**, gene-disjoint OOF | `viral_twin` (EBV) | 7 062 | 0.5275 | 0.5245 | 0.5285 |
| **EBV → EBV**, gene-disjoint OOF | `microt_twin` (EBV) | 1 640 | 0.6256 | 0.6274 | 0.6238 |
| labels permuted in-pair (control) | `kshv_hyb_min2_twin` | 10 877 | — | 0.5016 | 0.6129 ⚠ |

Nothing moves anywhere, at either head capacity. Two readings are ruled out by construction:
EBV decoys are drawn within EBV (asserted), so a KSHV-trained head gets no credit for merely
recognising KSHV miRNA sequences; and window overlap between the KSHV training pairs and the
EBV test pairs is 1 and 2 pairs respectively, so the null is not a saturation artefact.

**The EBV→EBV row is what makes the transfer null readable.** A probe trained on EBV *itself*
also fails to beat zero-shot, so those sets have no headroom for any readout of this
representation — the KSHV→EBV null is a ceiling, not a failure to transfer. That is
independent support for the curation reading of the 0.527 → 0.630 → 0.815 gradient
(`results/viral/README.md` §R4): it rules out "the model has simply never seen a viral miRNA".

**Why the MLP control is 0.613 and not 0.5.** Label-free statistics of the frozen embedding
already beat chance on the twin task, because the representation encodes "this is a real
site" partly in how much of it switches on, and a positive and its twin differ in exactly
that:

| label-free statistic (no label used) | `kshv_hyb_min2_twin` | `viral_twin` (EBV) | `microt_twin` (EBV) |
| --- | ---: | ---: | ---: |
| `‖h‖` | 0.6108 | 0.5197 | 0.5244 |
| `mean(h)` | 0.7140 | 0.5210 | 0.5695 |
| count of active units (`h > 0`) | **0.7446** | 0.5231 | 0.5933 |
| *trained classifier head, for reference* | *0.8148* | *0.5275* | *0.6256* |

The active-unit count alone recovers 78% of the trained head's margin over chance on KSHV.
Balanced in-pair flipping cancels the true direction exactly for a *linear* readout, but a
nonlinear head fitted to pure noise is free to latch onto activation magnitude, which is
label-correlated by the route above. So the **MLP control certifies nothing** and the MLP
arm is reported only as a capacity check on the point estimate; the linear arm is the one
whose control is interpretable.

### 3i. EBV CLASH reprocessed from raw reads → `data/viral/ebv_clash/*.tsv`

**Why this exists.** The EBV supplement (Ungerleider 2021, PMID 33956915) publishes
*(miRNA, gene)* pairs with no coordinates, which is why §3e can only support a gene-level
arm. GEO's processed files are no better: GSE147228's six CLASH tables are two columns —
a pair and one normalised value — with no coordinates, no MFE and no expression. The raw
chimeric reads are in SRA, so the coordinates are recoverable only by calling the
chimeras again. That turns EBV from a pair-level footnote into a second window-level
virus, in two cell lines neither of which is in the KSHV arm.

**Source.** SRA runs under GSE147228, six libraries, single-end 100–101 nt, 22 GB of
`.sra`:

| GEO sample | run | cell line | reads | `.sra` |
| --- | --- | --- | ---: | ---: |
| GSM4421231–233 | SRR11351365–367 | Akata (Burkitt's lymphoma, B cell) | 133.4 / 121.7 / 91.7 M | 5.10 / 4.37 / 3.28 GB |
| GSM4421234–236 | SRR11351368–370 | SNU719 (gastric carcinoma) | 164.1 / 48.8 / 40.4 M | 6.16 / 1.69 / 1.40 GB |

Cell lines are read from the GEO sample titles ("Akata CLASH 1–3", "SNU719 CLASH 1–3"),
not inferred from yield.

**Pipeline** (`src/viral/ebv_clash/`, one library at a time via `process_library.sh`):

1. **Download and dump** — `fasterq-dump`. Intermediates are deleted as each stage
   consumes them; only the `.hyb` survives, which is all `hyb_sites.py` needs.
2. **Trim** the miRCat-33 3′ linker the paper names (`TGGAATTCTCGGGTGCCAAGG`), `-m 34`
   (two halves of ≥17). Reads that never reached the adapter are kept: a 100-nt read can
   hold both halves without read-through. 90.5% of reads carried the adapter.
3. **Collapse** identical sequences, hyb style, writing the count as the id suffix
   (`6008_59` = 59 reads), which is exactly where `hyb_sites.py --min-reads` reads support
   back from. 40.4 M reads → 3.89 M unique, in the smallest library.
4. **Align** with the paper's exact bowtie2 parameters (`--local -D 20 -R 3 -N 0 -L 16
   -k 20 -i S,1,0.50 --score-min L,18,0 --ma 1 --np 0 --mp 2,2`) against one index of
   spliced GENCODE v47 transcripts plus miRBase v22.1 hsa+ebv matures (`export_refs.py`;
   387 913 transcripts, 564 Mb, 2 833 matures). The SAM is piped, never written: at
   `-k 20` over millions of reads it would be hundreds of GB.
5. **Call chimeras** (`call_chimeras.py`) — a read is a chimera when its best miRNA
   alignment and its best transcript alignment cover two near-disjoint stretches of the
   same read. Output is the 15-field `.hyb` line `hyb_sites.py` already parses.
6. **Site schema** via the unchanged `hyb_sites.py`, with `--study ungerleider2021-{snu719,akata}`
   and `--ko-groups ''`, so the EBV sites get the right provenance and are not judged
   against a knockout arm EBV does not have.

**This replaces hyb's `detect` step, not hyb.** hyb is not in bioconda and its `analyse`
step needs licence-gated UNAFold; the only thing this arm wants from it is the chimera
call. Since `hyb_sites.py` re-anchors every target half by searching the transcript for
the read's own sequence (§3a step 2), the reference coordinate the caller emits is a
tie-break hint and does not have to be exact.

**Yield.** 1 272 699 chimeras over the six libraries (541 139 EBV, 731 560 host):

| output | ≥1 read | ≥2 reads |
| --- | ---: | ---: |
| `snu719_sites.tsv` (EBV miRNAs) | 109 798 | 41 384 |
| `snu719_host.tsv` (human miRNAs, same reads) | 148 204 | 55 835 |
| `akata_sites.tsv` | 1 776 | 252 |
| `akata_host.tsv` | 17 269 | 2 288 |

Akata's three libraries gave 100 904 chimeras to SNU719's 1 171 795 — a ~12× depth
difference that is in the libraries, not the pipeline, and it is the whole reason the
Akata arm is small enough to need a caveat.

**Gates.** The standard anchoring gate passes on both cell lines: 363 164/408 888 =
**0.8882** (SNU719) and 24 713/27 035 = **0.9141** (Akata), against the 0.80 threshold and
the KSHV arm's 0.949. As in §3a the stated spans are unusable — only 37.5% of Akata's
halves sit at the stated v47 position — so each site is placed by its own sequence.

**Correctness check the KSHV arm never had.** The authors published pooled pair tables
from these same reads (`ppat.1009217.s015.xlsx`), so our calls can be checked against
theirs. Recall of *their* pairs, by *their* hybrid-CPM rank:

| their pairs, by their own support | SNU719 | Akata |
| --- | ---: | ---: |
| top 100 | **0.880** | **0.860** |
| 100–500 | 0.858 | 0.830 |
| 500–1 000 | 0.838 | 0.748 |
| 1 000–5 000 | 0.789 | 0.584 |
| tail | 0.643 | 0.758 |
| all pairs / genes shared | 0.661 · 8 368 of 8 714 genes | 0.638 · 2 811 of 3 255 |

The gradient is the point: recall is highest where their support is highest and decays
into their single-read tail. Noise would be flat. Asymmetry in the other direction is
expected and is not a failure — they report every hybrid, we keep only mRNA targets that
re-anchor in v47, and the comparison is at gene level because their mRNA column is a
symbol. `validate_pairs.py` reproduces the table.

**The reads are not fetched; the outputs are deposited.** Rebuilding this arm from the
reads needs 22 GB of SRA, an `sra-tools` + `cutadapt` + `bowtie2` environment, an 820 MB
index (~1 h to build) and ~6 h of alignment and calling, so `fetch_data.sh` does not do it.
It instead fetches, from Zenodo 10.5281/zenodo.25240227,
`mreseeker_viral_ebv_v2.tar.gz` (33 MB -> 172 MB: the site sets, the six
twin sets and the twin prediction caches) whenever an EBV twin set is missing, and
`mreseeker_viral_ebv_scan_v2.tar.gz` (458 MB -> 894 MB: both scan spaces and every score
array) when `MRESEEKER_VIRAL_EBV_SCAN=1`. Everything downstream of the `.tsv` files runs
from the committed scripts unchanged, whichever way the `.tsv` files arrived.

### 3j. TargetScan 7 context++ on a custom miRNA → `scores_TargetScan7ctx.npy`

`targetscan_context.py`, run in `dependencies/targetscan` (perl 5.32 + ViennaRNA 2.6.4).
This is the **other** TargetScan: the panel already carries `TargetScanCnn_McGeary2019`,
the 2019 biochemical CNN scored on 50-nt windows through miRBench, and this is the classic
TargetScan 7 seed-match + context++ pipeline (Agarwal et al. 2015), run from TargetScan's
own distributed Perl on a miRNA it has never annotated. Both are reported, as two
predictors.

**This is not the web page called "TargetScan Custom"**, which is §3k's
`TargetScanS_Custom` — the suffix this predictor used to carry was dropped for exactly that
reason. That page is a different and older thing — headed "TargetScanHuman
5.2 Custom", running TargetScanS (Lewis et al. 2005), taking only nucleotides 2-8 and
reporting *conserved* sites only, with no context++ score. Running context++ on a novel
miRNA is instead what TargetScan's FAQ tells you to do yourself: "you can download the
TargetScan code ... and run the TargetScan algorithm on any set of seed regions you want",
and the same download pages ship the context-score scripts. That is the route taken here,
so this is the current TargetScan method applied to a viral miRNA rather than a
reproduction of any web tool's output.

TargetScan's own Perl is run unmodified, in three stages:

```
targetscan_context.py prepare --arm utr3   # TargetScan's five input files, from the scan space
targetscan_context.py run     --arm utr3   # targetscan_70.pl -> count_8mers -> context_scores.pl
targetscan_context.py project --arm utr3   # scored sites -> this arm's score vector
```

`froc_scan.py score` then picks it up with no change, because it discovers predictors by
globbing `scores_*.npy`.

**It is in the free-response arm only, and that is arithmetic rather than taste.**
TargetScan emits a row only where there is a 7mer-A1, 7mer-m8 or 8mer. Measured on the
shipped twin sets with `sites.py`, the pairs where *both* arms carry such a site are 5 of
10 877 (`kshv_hyb_min2`) and 17 of 37 571 (`ebv_snu719_min2`) — 0.05% either way. Every
other pair is settled by seed presence alone, so with "no site" scored as worst the twin
AUC is pinned to `0.5 + (pos_only − neg_only)/2` = **0.565** and **0.564**, against the
Seed6mer baseline's 0.576. A twin number here would restate seed presence, not measure
context++, so none is produced. Restricting to seed-bearing positives does not rescue it:
that hands TargetScan a near-1.0 for free, because the twin is unscoreable in ~96% of
those pairs. Both directions are degenerate; free response is not.

In free response the same limitation is a **measured ceiling** instead. TargetScan cannot
call a window it emits no row for, so its recall is capped by the share of observed sites
carrying a canonical seed — 13.5% of `kshv_hyb_min2` positives overall, 17.3% within the
3'UTR stratum — at *every* threshold, and the scan confirms it: on `utr3` it saturates at
462 of 2 567 sites (18.0%) and cannot spend a budget past ~8 200 false calls. The small
excess over 17.3% is expected, since a window is called when a scored site falls anywhere
inside it, not only at the MRE. It holds on all three scans, and the ceiling moves with the
seed-bearing fraction rather than sitting at a fixed value, which is the test that it is
structural:

| scan | 3'UTR positives with a 7mer+ site | saturates at | budget it cannot spend past |
| --- | ---: | ---: | ---: |
| `kshv_hyb_min2` | 17.3% | 462 / 2 567 = 18.0% | ~8 200 false calls |
| `ebv_snu719_min2` | 17.0% | 2 183 / 12 640 = 17.3% | ~69 000 |
| `ebv_akata_min2` | 42.7% | 47 / 109 = 43.1% | ~580 |

Decisions the numbers depend on:

- **Per transcript, then max to the gene.** The scan space is a per-gene genomic *union*
  of 3'UTR intervals (§3f), which is no single transcript and so has no UTR length, no
  distance-to-end and no matching ORF — three things context++ reads. TargetScan is
  therefore run on each real transcript that contributed intervals (1 640 UTRs over 1 260
  genes on KSHV; 7 272 over 4 866 on SNU719; 88 over 82 on Akata) and a genomic position takes the maximum over
  the transcripts covering it, which is the rule the arm already applies to positives.
- **PCT is `NA`, which the script reads as a zero contribution.** The upstream
  `targetscan_70_BL_PCT.pl` needs multi-species alignments and branch lengths. For a
  virally encoded miRNA there is nothing to conserve — no other species carries
  ebv-miR-BART7 — so PCT is undefined, not merely unavailable, and 0 is its correct value.
  The BL_PCT file is synthesised from the site-finder output with `Pct = NA`, which
  `targetscan_70_context_scores.pl` turns into a zero contribution at its line 328.
  Verified on TargetScan's own sample data: the PCT column is 0 on every row and no other
  column moves except the totals it feeds.
- **AIR = 1, so weighted context++ equals context++.** The scan space is a per-gene union,
  i.e. one effective isoform, so the affected-isoform ratio is 1 by construction. The AIRs
  file is written here rather than TargetScan's being reused (whose UTRs are all absent
  from this analysis, which would make the operative value implicit behind 100% warnings);
  `project` asserts the consequence.
- **Score orientation and the no-site sentinel.** Context++ is a repression score, so the
  stored score is `−context++`. A window TargetScan emits no site for gets a finite
  sentinel far below every real score, **not** NaN: NaN is `valid.npy`'s meaning ("could
  not be scored at all"), and reusing it would drop 86% of the scan from the denominator
  and flatter the false-call count. These are valid windows TargetScan declines to call,
  which is the fact being measured.
- **Accessibility is asserted, not assumed.** If `RNAplfold` cannot be run the context++
  script sets every SA contribution to 0 and carries on — a different model from the one
  targetscan.org serves, reached without an error. `run` therefore checks both the
  `_lunp` files and the SA column and refuses the output otherwise. This fired for real
  during development: UTR ids were first written as `<gene>|<transcript>`, the script
  interpolates that id into an unquoted shell command, and the `|` was read as a pipe, so
  RNAplfold never ran. Ids are now asserted alphanumeric, and the versionless ENST serves
  alone with `utr_index.tsv` carrying the gene mapping.

**Window attribution matches `froc_scan.index_arm`, including its asymmetry.** A site
spanning `[a, b)` is attributed to window centres `b − 25 < p < a + 25` — the window must
*contain* the site — because that is the rule `index_arm` applies to positives. Note this
is not the overlap rule that function's own comment derives (`a − 25 < p < b + 25`), and
it is ~2.5 windows per positive rather than the "~8" `froc_scan.py`'s module docstring
states; in the `utr3` arm it is also why 6 of 2 573 positives map to no row at all and are
dropped from the denominator (P = 2 567). The convention is matched rather than corrected,
so that predicted calls and observed hits stay commensurable. It applies to every
predictor in the arm equally and no number here depends on which rule is chosen, but it
should be reconciled: see `results/viral/README.md`.

### 3k. TargetScan Custom, the conserved-site tool → `scores_TargetScanS_Custom.npy`

`targetscan_conserved.py`, run in the same `dependencies/targetscan` environment with two
further Perl modules (`Statistics::Lite`, `Bio::TreeIO`). This is the **third** TargetScan
in the panel, and the only one that is literally the thing targetscan.org serves under the
name "TargetScan Custom": the page headed *TargetScanHuman 5.2 Custom*, which takes
nucleotides 2–8 of a novel small RNA and reports **conserved** 8mer and 7mer sites, citing
TargetScanS (Lewis et al. 2005). It computes no context++ score.

So §3j and §3k are not two framings of one thing; they answer different questions:

| | §3j `TargetScan7ctx` | §3k `TargetScanS_Custom` |
| --- | --- | --- |
| Question | what does TargetScan's *current method* say about this viral miRNA? | what does a virologist actually *get from the website*? |
| Algorithm | TargetScan 7 seed match + context++ (Agarwal 2015) | TargetScanS (Lewis 2005) + branch-length conservation |
| Sites reported | every 7mer+ site | only those passing a BL threshold |
| Score | −context++ | branch length |
| Provenance | the route TargetScan's FAQ points to for a novel miRNA | the Custom page itself |

Conservation comes from TargetScan's own 84-species 3'UTR alignment and its own unmodified
Perl, in three stages: `targetscan_70_BL_bins.pl` assigns each UTR a conservation bin,
`targetscan_70.pl` finds sites and groups them across orthologous positions, and
`targetscan_70_BL_PCT.pl` turns each group into a branch length and flags the site
conserved against site-type-specific thresholds — **8mer ≥ 0.8, 7mer-m8 ≥ 1.3, 7mer-1A
≥ 1.6** (`README_BL_PCT_70.txt`). On TargetScan's own sample data this chain reproduces
their shipped `targetscan_70_output.BL_PCT.txt` **byte-identically**, all 214 rows — a
tighter check than §3j's, which differs in SA by ViennaRNA version drift.

```
targetscan_conserved.py prepare --arm utr3   # filter the 84-species alignment, write inputs
targetscan_conserved.py run     --arm utr3   # BL_bins -> targetscan_70 -> BL_PCT
targetscan_conserved.py project --arm utr3   # conserved human sites -> this arm's score vector
```

The same three stages run on the EBV cell lines with `--dataset`, after which the arm is
scored by `froc_scan.py` exactly like every other predictor:

```
for ds in ebv_snu719_min2 ebv_akata_min2; do
  for c in prepare run project; do
    targetscan_conserved.py $c --arm utr3 --dataset $ds
  done
  froc_scan.py score   --arm utr3 --dataset $ds
  froc_scan.py ladder  --arm utr3 --dataset $ds
  froc_scan.py subsets --arm utr3 --dataset $ds
done
```

`run` is the slow stage: `targetscan_70_BL_bins.pl` parses a phylogeny per UTR through
BioPerl, so wall time scales with UTR count — ~17 min for KSHV's 1 957 UTRs and a few hours
for SNU719's 7 126. Akata has only 120 UTRs and finishes in minutes, but 109 scanned
positives is too few for a ladder or gene-subset row (the smallest rung is 500), so only
`score` is meaningful there.

**Why a viral miRNA is the adversarial case, and why that is the point.** Site conservation
here is a property of the *human* 3'UTR, not of the miRNA: the question is whether a 7mer
match at a human position is also present at the orthologous position in other
vertebrates. That is well defined for any 7mer — which is exactly why the Custom page can
offer "novel small RNAs" at all. But a BART or K12 seed is arbitrary with respect to human
3'UTR evolution; no vertebrate lineage has been under selection to retain sites for a
herpesvirus miRNA. A genuine viral target site therefore has no reason to be conserved, and
the filter should remove most true positives for reasons that have nothing to do with
targeting. What this arm measures is a property of the *tool's premise*. The unfiltered
7mer+ ceiling is already measured in §3j and is not re-measured here.

Decisions the numbers depend on:

- **A zero is a result, not a failure — so a positive control carries the claim.** A viral
  miRNA having no conserved site is the expected outcome, and is indistinguishable from a
  silently broken species list or missing phylogeny, both of which also yield zero.
  `prepare` therefore adds **let-7** as a family alongside the viral miRNAs, over the same
  genes, the same alignment and the same thresholds. `run` asserts that let-7 comes back
  with conserved sites and refuses the output otherwise; a viral zero can only be read once
  that passes. let-7 is not in the scan space, so `project` drops it as "miRNA not in scan
  space" and it cannot reach the grid.
- **All 84 species are listed for every viral family.** `targetscan_70.pl` looks for sites
  only in species where a family is annotated, so conservation cannot be assessed unless the
  seed is sought in all of them — which is what the Custom page does for a novel small RNA.
- **Conserved sites are ranked by branch length.** The web tool emits a set, not a ranking,
  which would give a single operating point. BL is continuous and is the quantity its own
  threshold is applied to, so this arm keeps only the sites the tool would show (conserved
  flag `x`) and ranks those by BL. The loosest threshold therefore reproduces the tool's own
  output exactly — every site it would list and no other — and the curve above it says only
  how those sites order among themselves.
- **Coordinates are anchored by sequence, not by annotation.** TargetScan's alignment is
  keyed to its own RefSeq-based UTR set, whose human 3'UTR for a gene is generally not the
  GENCODE 3'UTR this scan is built from. Rather than assume they agree, `project` takes each
  conserved site with 12 nt of flank either side from TargetScan's *own* human UTR and
  locates that 32-nt string in this arm's transcript 3'UTR, requiring a unique match. A site
  whose anchor is absent or repeated is dropped and counted, so an annotation difference
  costs recall visibly instead of silently misplacing a site.
- **PCT is `NA` throughout**, for the reason given in §3j, and is unused — the conserved
  flag comes from BL, not from PCT.
- **6mers are discarded.** `targetscan_70.pl` reports them, the Custom page does not show
  them, and `targetscan_70_BL_PCT.pl` has no BL threshold for them.
- **The 7.3 GB alignment is opt-in.** `fetch_data.sh` fetches it only under
  `MRESEEKER_VIRAL_CONSERVED=1`; every other arm runs without it.

What each scan actually ran, and what the control said:

| `utr3` scan | genes matched | human UTRs | let-7 control, conserved 7mer+ | viral, conserved 7mer+ | placed on the grid |
| --- | ---: | ---: | ---: | ---: | ---: |
| `kshv_hyb_min2` | 1 260 / 1 260 | 1 957 | 238 / 544 (43.8%) | 1 528 / 13 259 (11.5%) | 1 321 / 1 528 |
| `ebv_snu719_min2` | 4 866 / 4 866 | 7 126 | 783 / 1 906 (41.1%) | 11 137 / 91 430 (12.2%) | 9 726 / 11 137 |
| `ebv_akata_min2` | 82 / 82 | 120 | 18 / 40 (45.0%) | 244 / 1 546 (15.8%) | 186 / 244 |

Every gene in every scan was found in TargetScan's UTR set, so no recall is lost to gene
matching; the shortfall between the last two columns is the sequence anchor failing to
locate a unique match in this arm's GENCODE 3'UTR, which is counted against the predictor
rather than hidden by shrinking the evaluation set. The control separates from the viral
miRNAs by 3–4× in every scan.

Window attribution is §3j's rule, unchanged.



## 4. Scripts

| script | role | output |
| --- | --- | --- |
| `fetch_data.sh` | inputs; fetches and verifies the data deposit | `data/viral/ref/`, `data/viral/hyb/`, `data/mirbench_orig/` |
| `deposit_manifest.txt` | what **both** Zenodo deposits contain, file by file and by tier (not a script) | — |
| `tarbase_api.py`, `fetch_tarbase_viral.py` | cached TarBase REST crawl | `tarbase_viral_sites.tsv` |
| `microt_sites.py` | microT-CNN's published sites | `microt_sites.tsv` |
| `hyb_sites.py` | `.hyb` → site schema; read support; re-anchoring; knockout check | `kshv_hyb_sites*.tsv`, `hosthyb_sites.tsv` |
| `gene_pairs.py` | attested (miRNA, gene) pairs | `gene_pairs.tsv` |
| `ebv_clash/process_library.sh` | one SRA run → `.hyb` (§3i): dump, trim, collapse, align, call | `data/viral/sra_ebv_clash/*.hyb` |
| `ebv_clash/export_refs.py` | the CLASH bowtie2 references: spliced v47 transcripts, hsa+ebv matures, ENST biotypes | `data/viral/clash_ref/` |
| `ebv_clash/call_chimeras.py` | bowtie2 `--local` SAM → `.hyb`; stands in for hyb's `detect` | `*.hyb` |
| `ebv_clash/validate_pairs.py` | do our calls reproduce the authors' published pair list? | printed |
| `transcripts.py` | GENCODE v47 models (387 944 transcripts, cached): liftover, regions, 3'UTRs | `ref/transcripts_*.pkl` |
| `genome.py`, `sites.py` | stdlib faidx; canonical seed-site rules (8mer/7mer-m8/7mer-A1/6mer) | — |
| `gates.py` | containment + seed-enrichment gates | printed |
| `build_windows.py` | the single window cutter | `*_positives.tsv`, `*_meta.tsv` |
| `spliced_windows.py` | spliced-window counterfactual sets (§3g) | `*_spliced_positives.tsv`, `*_spliced_meta.tsv` |
| `make_negatives.py` | twin / siteswap / provenance negatives | `*_twin.tsv` etc. + `*_strata.tsv{,.sha256}` |
| `cachekey.py` | content fingerprints: what a cached array is allowed to be read against | `*.sha256` sidecars |
| `eval_viral.py` | predict + score, all site sets; `selfcheck` asserts the pooled-CI fast path against sklearn | `results/viral_evaluation.csv` |
| `eval_transcript.py` | gene-level arm | `results/viral_genelevel.csv` |
| `microt_recall.py` | interaction-level recall + matched-FPR sweep | `results/viral_microt_*.csv` |
| `tarbase_vs_hyb.py` | TarBase vs reads diagnostic | printed |
| `null_placement.py` | do stated coordinates beat a within-gene random null? (`--test` runs its unit tests) | printed |
| `coordinate_space.py` | are TarBase's coordinates genomic, or transcript offsets written as genomic? (`--test`) | printed |
| `restratify_v47.py` | recompute `gene_location` from the v47 GTF (`--dry-run` to preview) | rewrites a `*_meta.tsv`, backup `.preV47` |
| `froc_scan.py` | scan whole 3'UTRs/transcripts; free-response recall at a matched false-call budget | `results/viral_froc_*.csv` |
| `targetscan_conserved.py` | TargetScan Custom, the conserved-site tool, as a free-response competitor (§3k): filters the 84-species alignment, runs BL_bins/targetscan_70/BL_PCT, projects conserved human sites onto the scan grid | `froc/<arm>/scores_TargetScanS_Custom.npy` |
| `targetscan_context.py` | TargetScan 7 context++ on a custom miRNA, as a free-response competitor (§3j): prepares TargetScan's inputs, runs its Perl, projects the scored sites onto the scan grid | `froc/<arm>/scores_TargetScan7ctx.npy` |
| `froc_yield.py`, `panel_froc_yield.py` | predicted sites per miRNA at every operating point of the published curve; its figure | `results/viral_froc_yield_*.csv` |
| `finetune.py` | frozen-backbone probes (§3h): headroom on KSHV, KSHV→EBV transfer, label-free embedding summaries | `results/viral_probe.csv`, `data/viral/{emb,logit}_*.npy` |
| `panel_viral.py` | figure | `results/figures/panel_viral.*` |
| `check_expected.py` | regression test: the eight reported CSVs value by value, and the published tables re-derived from them (`--tables-only` for that check alone) | `OK` / `FAIL` |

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
# The three environments: MRESeeker and every build step under dependencies/cnn, the
# miRBench competitors under dependencies/mirbench (Python 3.8 + TF 2.13 + torch 1.9), and
# TargetScan's own Perl under dependencies/targetscan (perl + ViennaRNA, for §3j). The
# third exists because mirbench pins ViennaRNA as a *PyPI* dependency, which supplies the
# RNA Python module and no command-line RNAplfold, and that environment is pinned to
# reproduce the published competitor arrays and must not be altered to add a binary.
MB="pixi run --frozen --manifest-path dependencies/mirbench/pixi.toml python3"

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

# EBV CLASH arm (§3i). Reprocessing from SRA is optional and expensive: ~22 GB of
# reads, a 820 MB bowtie2 index (~1 h), ~6 h of alignment + chimera calling.
python3 src/viral/ebv_clash/export_refs.py
cat data/viral/clash_ref/{transcriptome,mirnas}.fa > data/viral/clash_ref/combined.fa
bowtie2-build --threads 48 data/viral/clash_ref/combined.fa data/viral/clash_ref/clash_idx
for srr in SRR11351365 SRR11351366 SRR11351367 SRR11351368 SRR11351369 SRR11351370; do
  bash src/viral/ebv_clash/process_library.sh "$srr" 48
done
for cl in snu719:'SRR1135136[89],SRR11351370' akata:'SRR1135136[567]'; do
  name=${cl%%:*}; glob=${cl#*:}
  python3 src/viral/hyb_sites.py --hyb "data/viral/sra_ebv_clash/{$glob}.hyb" \
        --study ungerleider2021-$name --ko-groups '' \
        --mirna-prefixes ebv- --min-reads 1,2 \
        --out data/viral/ebv_clash/${name}_sites.tsv \
        --host-out data/viral/ebv_clash/${name}_host.tsv
done
# windows + twin negatives, both tiers and both host controls
for set in snu719_sites:ebv_snu719:ebv- snu719_sites_min2:ebv_snu719_min2:ebv- \
           akata_sites:ebv_akata:ebv-  akata_sites_min2:ebv_akata_min2:ebv- \
           snu719_host:ebv_snu719host:hsa- akata_host:ebv_akatahost:hsa-; do
  src=${set%%:*}; rest=${set#*:}; pre=${rest%%:*}; mir=${rest#*:}
  python3 src/viral/build_windows.py --sites data/viral/ebv_clash/$src.tsv \
        --mirna-prefixes $mir --out data/viral/${pre}_positives.tsv \
        --meta data/viral/${pre}_meta.tsv
  python3 src/viral/make_negatives.py --prefix $pre --only twin \
        --positives data/viral/${pre}_positives.tsv --meta data/viral/${pre}_meta.tsv
done
python3 src/viral/ebv_clash/validate_pairs.py 'SNU719 EBV hybrids' \
      data/viral/ebv_clash/snu719_sites.tsv       # provenance check, printed

# gene-level arm
python3 src/viral/gene_pairs.py
python3 src/viral/eval_transcript.py build

# predict and score
$MB src/viral/eval_viral.py predict \
      TargetScanCnn_McGeary2019 Random        # Seed6mer/MRESeeker run under pixi
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 \
      src/viral/eval_viral.py predict MRESeeker
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 src/viral/eval_viral.py score
pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3 src/viral/eval_transcript.py score
python3 src/viral/microt_recall.py

# free-response arm (R1b). predict is the expensive step: MRESeeker ~40 min,
# TargetScanCnn ~11.5 h at 145 rows/s over 5 977 100 rows.
PX="pixi run --frozen --manifest-path dependencies/cnn/pixi.toml python3"
$PX src/viral/froc_scan.py build   --arm utr3
$PX src/viral/froc_scan.py predict MRESeeker Seed6mer Random --arm utr3
$MB src/viral/froc_scan.py predict \
      TargetScanCnn_McGeary2019 --arm utr3
# TargetScan 7 context++ (§3j). Its own three stages, in its own environment; `run` is
# ~25 min on KSHV, almost all of it RNAplfold over the 1 640 transcript 3'UTRs.
$PX src/viral/targetscan_context.py prepare --arm utr3
$PX src/viral/targetscan_context.py run     --arm utr3
$PX src/viral/targetscan_context.py project --arm utr3
$PX src/viral/froc_scan.py score   --arm utr3
$PX src/viral/froc_scan.py ladder  --arm utr3
$PX src/viral/froc_scan.py subsets --arm utr3

# the same arm on the two EBV cell lines (§3i). --workers shards the miRBench encoder and
# TF inference across processes: TargetScanCnn runs at ~1 290 rows/s on 56 workers against
# ~120 serial, which is 11 h rather than 5 days on SNU719's 54.2 M rows.
for ds in ebv_akata_min2 ebv_snu719_min2; do
  $PX src/viral/froc_scan.py build   --arm utr3 --dataset $ds
  $PX src/viral/froc_scan.py predict MRESeeker Seed6mer Random --arm utr3 --dataset $ds
  $MB src/viral/froc_scan.py predict \
        TargetScanCnn_McGeary2019 --arm utr3 --dataset $ds --workers 56
  for cmd in score ladder subsets; do
    $PX src/viral/froc_scan.py $cmd --arm utr3 --dataset $ds
  done
done
# context++ on both EBV cell lines (§3j). ~1 h on SNU719, almost all RNAplfold over its
# 7 272 transcript 3'UTRs; under a minute on Akata's 88. Re-score so the new column enters
# the tables; ladder and subsets decline Akata on their own (109 positives < the 500 rung).
for ds in ebv_akata_min2 ebv_snu719_min2; do
  for cmd in prepare run project; do
    $PX src/viral/targetscan_context.py $cmd --arm utr3 --dataset $ds
  done
  for cmd in score ladder subsets; do
    $PX src/viral/froc_scan.py $cmd --arm utr3 --dataset $ds
  done
done
$PX src/viral/froc_scan.py subsets --arm utr3   # recall/precision on ~500..2500-site gene subsets

# frozen-backbone probes (3h). Needs eval_viral.py predict MRESeeker to have run: the
# embeddings are verified against the cached pred_MRESeeker_*.npy. ~6 min for both heads.
# LD_LIBRARY_PATH must be unset -- an inherited CUDA path shadows the environment's
# libstdc++ and scipy's compiled extensions then fail to load.
env -u LD_LIBRARY_PATH $PX src/viral/finetune.py embed
env -u LD_LIBRARY_PATH $PX src/viral/finetune.py probe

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

**Intervals on the pooled metrics.** `results/viral_evaluation.csv` carries
`roc_auc_lo/hi` and `average_precision_lo/hi` beside the long-standing `twin_auc_lo/hi`,
from `eval_viral.pooled_ci`: a 2 000-draw percentile bootstrap **over twin pairs**, not
rows. The pairing is the point — a negative is its positive's own window re-paired with
another miRNA, so the two rows are not independent draws. On these sets it makes almost no
difference (0.0107 vs 0.0108 interval width for MRESeeker on `kshv_hyb_min2_twin`), but it
costs nothing and Akata's 239 pairs are where a difference would surface. Non-twin sets get
`NaN`, since there is no pair to resample.

Two cautions on reading them. `average_precision` depends on class balance, which a twin
set fixes at 50/50 by construction, so its interval is **not** comparable with the
free-response arm, where positives are 0.02–0.04% of slots. And a percentile bootstrap on
an AUC near 0.5 is mildly anti-conservative: on `viral_twin`, where MRESeeker sits at 0.530
[0.522, 0.539], the paired permutation `twin_p` is the test to lean on, not this interval.

Both statistics are recomputed per draw from value **counts** on a shared sorted grid
rather than by re-sorting — each resample is a multiset of the same ≤2n distinct scores, so
`bincount` plus a cumulative walk reproduces `roc_auc_score` and `average_precision_score`
exactly, ties included. Calling sklearn in the loop costs ~70 s for the largest set, ~7 h
across the 372 twin rows of a full run; this is ~100× faster. `eval_viral.py selfcheck`
asserts the equivalence on 20 real score arrays (5 sets × 4 predictors) and exits non-zero
past 1e-12; observed worst disagreement is **2.2e-16** on AUC and **3.3e-16** on AP.
`Seed6mer` is in that set deliberately: it emits a small integer, so most of its pairs tie,
and ties are where such a rewrite breaks. One trap worth naming — a grid value no draw
selected has `tp+fp == 0`, and `0 * NaN` silently poisons the AP sum, so the division is
guarded by `where=`; the first version of the check missed it because Python's
`max(0.0, nan)` returns `0.0`, reporting a NaN as perfect agreement.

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

**The miRBench competitors are encoder-bound, not GPU-bound.** Measured on this box,
TargetScanCnn spends 191 rows/s in miRBench's Python encoder (a `Bio.pairwise2` duplex
alignment per row) and 219 rows/s in TF inference, 102 rows/s combined on 1.5 of 64 cores.
A GPU can therefore buy at most ~2× — and `dependencies/mirbench` pins the plain CPU
`tensorflow 2.13.1` wheel with no CUDA runtime, so using one would mean rebuilding the
environment that produced every committed competitor number. Sharding both stages across
processes buys ~10–20× instead: `eval_viral.py --workers N` / `froc_scan.py --workers N`
(`mirbench_parallel.py`) forks a pool, builds the model once per worker and reassembles
results **by chunk index, not completion order**, raising a `RuntimeError` rather than
silently shifting rows if a shard comes back the wrong length. It touches only the
miRBench branch and is inert at `N <= 1`. Verified before use: on 6 000 cached KSHV rows
the parallel path reproduces the serial scores bit-identically (max abs diff 0.0, same NaN
pattern). Production throughput is ~1 290 rows/s at 56 workers, below the ~2 050 an
isolated benchmark gives, the difference being the per-chunk pool handoff.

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
