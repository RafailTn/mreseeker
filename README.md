# MRESeeker (CNN)

Predict whether a microRNA binds a candidate target site (MRE) on an mRNA, with a
**sequence CNN** that reads the raw miRNA and MRE sequences (~0.87 average
precision; chance = 0.5). No feature-extraction pass is needed, and `explain
--duplex` reports which bases pair and what kind of site the model relied on.

> **▶ Scan a gene in your browser — [rafailtn.github.io/mreseeker](https://rafailtn.github.io/mreseeker/)**
>
> Name a miRNA and a human gene; the page scores every 50-nt window of that gene's 3'UTR
> and lists the predicted sites. The model runs in the browser: nothing to install, nothing
> to clone, and no sequence leaves your machine.
> [How it works, and how to read the scores](#scan-a-gene-in-your-browser).

![Benchmark: average precision per model and test set](data/panel_benchmark_orig.png)

MRESeeker against published miRBench predictors on the four miRBench test sets and four chimeric eCLIP
cell-line sets (SAEC, SUM159PT, HSPC, Kasumi-1), all on the original 50-nt windows. Redraw with
`python3 src/figures/panel_benchmark_orig.py`, from `results/mirbench_orig_evaluation.csv` and
`results/mreseeker_orig_evaluation.csv`.

`src/eqtl_analysis/` applies the CNN to GTEx eQTLs that fall in miRNA target sites.

`src/viral/` tests whether the CNN generalises to **virally encoded miRNAs** targeting human
transcripts. The only prior evaluation of any model on this task, microT-CNN's, reports
recall on positives with no negatives and no competing tool -- but its 2789 EBV/KSHV sites
are published as a supplementary sheet, so the benchmark runs on that exact set, and on the
same 2243 interactions a uniform-random predictor clears microT-CNN's reported recall at
both of its thresholds, which is what reporting recall without negatives costs. Scored on
the **authors' own chimeric reads** (GSE101978) rather than on TarBase v9's rendering of
them, MRESeeker reaches twin AUC 0.82 overall on KSHV miRNA sites with >=2 chimeric reads
(0.85 3'UTR, 0.80 CDS, 0.78 seed-free) against 0.67 for TargetScanCnn, 0.58 for a 6mer seed
rule and 0.49 for random. On human miRNAs from the *same* libraries, cells and protocol it
scores 0.78, so viral miRNAs are if anything the easier case -- there is no viral deficit --
and 20 of the 22 KSHV miRNAs are novel to its training seeds. Getting there required
finding that TarBase v9's viral MRE coordinates miss the reads they came from by a median
only 5.3x a within-gene random null while agreeing on 86% of the interactions -- other
renderings of the same evidence reach 18-61x -- which is why the same model scores 0.53
on that export. A KSHV deletion mutant confirms the miRNA-to-site assignment end to end. A
gene-level arm over EBV+KSHV pairs, where the question is only whether a gene is a target
at all, separates far less well (AUROC 0.60 vs 0.56 and a validated 0.50 random floor);
see `results/viral/README.md` for the findings and `src/viral/README.md` for data provenance.
The inputs that are not publicly fetchable, with the derived site sets and prediction
caches, are deposited at [10.5281/zenodo.25053508](https://doi.org/10.5281/zenodo.25053508);
`bash src/viral/fetch_data.sh` downloads them.

Data: miRBench (Gresova et al., 2025), built on the AGO2 chimeric eCLIP of
Manakov et al. (2022).

---

## Scan a gene in your browser

**https://rafailtn.github.io/mreseeker/**

Pick a miRNA (miRBase name or a pasted mature sequence) and a gene (symbol, Ensembl gene,
or MANE transcript id). The page tiles that gene's 3'UTR into 50-nt windows, scores every
one, and lists the peaks with the miRNA/target duplex decoded for each. The model runs in the browser
through onnxruntime-web, so no sequence and no query leaves the machine.

It ships the MANE Select 3'UTR of 18,604 human genes (2-bit packed, 8.5 MB) and the
2,652 mature human miRNAs of `data/mirbase_mature_hg38.tsv`. First load pulls about 26 MB
and is then cached; a typical 3'UTR scores in well under a second.

Scores **rank windows within one scan**; they are not probabilities that a site is
functional, and a long 3'UTR wins on best-window score for reasons unrelated to binding.
The page says so. Its scores reproduce `src/cnn/predict_cnn.py` to 6e-07 across 592
windows, checked before release by the harness described in `src/webapp/`.

Prefer a download? `src/desktop/` builds a single-file executable for Windows, macOS and
Linux that serves the same page locally and opens it in your browser; releases are tagged
`desktop-v*`. The binaries are unsigned, so macOS and Windows will both warn — the link
above needs no download at all.

Source and build steps: `src/webapp/`. The deployed site is `docs/`.

---

## Installation

The environment is managed with [Pixi](https://pixi.prefix.dev/latest/installation/):

```bash
pixi install --manifest-path dependencies/cnn/pixi.toml        # PyTorch + Optuna (CUDA)
pixi install --manifest-path dependencies/mirbench/pixi.toml   # miRBench competitors
```

Each example first enters it with `pixi shell`, then runs the script.

Two environments, because the comparison spans two incompatible stacks: MRESeeker and
every build step run under `dependencies/cnn` (Python 3.12, torch 2.x), while the
published predictors it is compared against — `TargetScanCnn_McGeary2019`,
`miRBenchCNN_Manakov`, `Seed6mer`, `Random` — run through the miRBench package, which
needs Python 3.8, TensorFlow 2.13 and torch 1.9. The second manifest pins the exact
versions and the miRBench commit the committed competitor predictions were produced
with, so they can be recomputed rather than only reused: rebuilding
`pred_TargetScanCnn_McGeary2019_microt_twin.npy` from it reproduces the deposited array
bit for bit.

---

## Sequence CNN

### Predict

```bash
pixi shell --manifest-path dependencies/cnn/pixi.toml
python3 src/cnn/predict_cnn.py --checkpoint cnn_checkpoints/mreseeker.pt --input pairs.tsv -o predictions.tsv --mre-col mre_sequence --mirna-col mirna_sequence
```

- Input is a TSV with one MRE and one miRNA sequence per row; no `label` needed.
- Rows are de-duplicated on the miRNA+MRE sequence; `--no-dedup` scores every row.
- `--threshold` (default 0.5) sets the binary call.
- Checkpoints are self-contained (they store their own `model_args`), so any
  single checkpoint or k-fold member can be used on its own.

### Train

```bash
pixi shell --manifest-path dependencies/cnn/pixi.toml
python3 src/training/cnn/cnn_branches_mreseeker.py train --train train.tsv --val val.tsv --test test.tsv leftout.tsv --mre-col gene --mirna-col noncodingRNA --family-col noncodingRNA_fam --epochs 40 --batch-size 256 --lr 1e-3 --out cnn_checkpoints/cnn_mreseeker.pt
```

- `--folds K` — stratified group k-fold by miRNA family, writes `*_fold{1..K}.pt`.
- `--oof-out FILE` — with `--folds`, also writes out-of-fold predictions.
- `--no-val` — fit on the full training set without a validation split.
- `--test` — scores one or more labelled sets with the saved checkpoint (best validation epoch, or the last one with `--no-val`).

### Evaluate

Scoring a labelled file (a `label` column) prints metrics. Every subcommand defaults to
`mre_sequence` / `mirna_sequence` columns, so v7 tables need `--mre-col gene --mirna-col noncodingRNA`:

```bash
pixi shell --manifest-path dependencies/cnn/pixi.toml
# single checkpoint
python3 src/training/cnn/cnn_branches_mreseeker.py predict --checkpoint cnn_checkpoints/cnn_mreseeker.pt --input test.tsv --output test_pred.tsv --mre-col gene --mirna-col noncodingRNA [--error-dump errors.tsv]

# average of k-fold checkpoints over several test sets
python3 src/training/cnn/cnn_branches_mreseeker.py predict-ensemble --checkpoints cnn_checkpoints/cnn_mreseeker_fold*.pt --inputs test.tsv leftout.tsv --output-dir predictions --mre-col gene --mirna-col noncodingRNA
```

### Explain: which bases pair, and what kind of site

`explain` runs Integrated Gradients on the 2D pairing matrix. With `--duplex` it also
decodes that attribution map into the duplex the model relied on: an antiparallel,
bulge-tolerant alignment through the matrix (`src/training/cnn/duplex_decode.py`),
steered by the attribution (`--duplex-lambda`, 0 = sequence-only duplex).

```bash
python3 src/training/cnn/cnn_branches_mreseeker.py explain \
    --checkpoint cnn_checkpoints/mreseeker.pt \
    --input pairs.tsv --output explain.tsv --mre-col gene --mirna-col noncodingRNA \
    --duplex --duplex-report duplex.txt --report-top 50 --dump-matrix attr.npz
python3 src/cnn/plot_duplex.py --explain explain.tsv --npz attr.npz --out-dir duplex_png --top 6
```

Added columns (all values in logits):

| column | meaning |
|---|---|
| `duplex_type` | binding type of the decoded duplex (same names as `binding_types.py`, plus `.bulge` for a seed bulge) |
| `seq_type` | strict-register, sequence-only type, for comparison |
| `duplex_pairs` | `pos:j:kind:attr;…` per miRNA position (1-based pos, 0-based MRE j; kind WC/GU/MM/bulge) |
| `dlogit_seed/central/supp/tail` | logit drop when the duplex cells of miRNA positions 1–8 / 9–12 / 13–17 / 18+ are zeroed |
| `dlogit_duplex`, `dlogit_random` | whole duplex zeroed vs. the same number of random cells (control) |
| `attr_*`, `duplex_frac` | IG mass on those cells; share of positive IG mass that sits on the duplex |

`duplex.txt` shows an IntaRNA-style diagram per row (`|` WC, `:` G·U, lower-case = unpaired,
`s` = seed 2–8, `3` = supplementary 13–16). On a 3,000-row GSE304955 sample, zeroing the
decoded duplex costs +0.41 logit on average, against 0.00 for random cells, and correlates
0.95 with logit − baseline. So the duplex accounts for the prediction, rather than just
being drawn over it. The type is most trustworthy where `prob` and `duplex_frac` are high.
On low-scoring pairs the attribution is diffuse and the decoded duplex is mostly chemistry.

### Hyper-parameter search

```bash
pixi shell --manifest-path dependencies/cnn/pixi.toml
python3 src/training/cnn/optuna_cnn_mreseeker.py --train train.tsv --val val.tsv --mre-col gene --mirna-col noncodingRNA --trials 50 --epochs 30 --ckpt-dir optuna_ckpts --storage optuna_mreseeker.db
```

Maximises validation AUPRC (TPE sampler, median pruner). Every checkpoint it
writes can be scored directly with `predict_cnn.py`.

---

## Repository layout

```
src/cnn/              CNN inference (predict_cnn.py), duplex plots (plot_duplex.py)
src/training/cnn/     CNN model + training/explain CLI, duplex decoder, Optuna search
src/eqtl_analysis/    GTEx eQTL scoring with the CNN
src/figures/          README benchmark panel (+ poster_style.py palette)
src/viral/            viral-miRNA benchmark: qCLASH hybrids, microT-CNN's own set, TarBase v9
src/webapp/           build scripts for the browser app (ONNX export, 3'UTR database)
src/desktop/          downloadable executables: launcher + PyInstaller spec
docs/                 the deployed browser app, served by GitHub Pages
cnn_checkpoints/      shipped CNN checkpoint
data/                 eQTL fragment tables and the CNN-TP pair sets
dependencies/cnn/      Pixi manifest (MRESeeker, builds, figures)
dependencies/mirbench/ Pixi manifest (the published predictors it is compared against)
```

---

## Citations

- Gresova, K., et al. (2025). miRBench datasets (v6). Zenodo. https://doi.org/10.5281/zenodo.14734014
- Skoufos, G., et al. (2024). TarBase-v9.0. *Nucleic Acids Research* 52, D304-D310. https://doi.org/10.1093/nar/gkad1071
- Zacharopoulou, E., et al. (2025). microT-CNN. *Briefings in Bioinformatics* 26, bbae678. https://doi.org/10.1093/bib/bbae678
- Ungerleider, N., et al. (2021). EBV miRNAs ... immune escape. *PLoS Pathogens* 17, e1009217. https://doi.org/10.1371/journal.ppat.1009217
- Gay, L. A., et al. (2018). qCLASH identifies KSHV microRNA targets in endothelial cells. *Journal of Virology* 92, e02138-17. https://doi.org/10.1128/JVI.02138-17
- Manakov, S. A., et al. (2022). Scalable and deep profiling of mRNA targets for individual microRNAs with chimeric eCLIP. bioRxiv. https://doi.org/10.1101/2022.02.13.480296
