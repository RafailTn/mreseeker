# Seed sites in the ±50 nt flanks of the 50-nt MRE window

Some chimera positives have no canonical seed site (8mer, 7mer-m8, 7mer-A1, 6mer, offset-6mer) for their miRNA in the
50-nt window but have one within ±50 nt of it. These scripts test whether those sites are real. None of them uses a
CNN, a GPU or the raw sequencing data.

| script | question | output in `results/flank_seeds/` |
|---|---|---|
| `flank_stats.py` | Are flank seeds more common in positives than negatives, and how far from the window are they? | `seed_flank_by_class.tsv`, `seed_flank_distance.tsv` |
| `site_type_distance.py` | Is the excess specific to the paired miRNA (control: a miRNA of another family with the same seed GC), and for which site types and distances? | `site_type_distance.tsv` |
| `readouts.py` | Do flank-seed sites gain AGO2 when their miRNA is over-expressed (Expt8)? Are they same-species in human/rat mixed lysates? | `occupancy.tsv`, `mixing.tsv` |
| `check_expected.py` | Does a rerun match `expected/`? | |

`common.py` holds the seed rules and paths; `fetch_data.sh` downloads the inputs.

## Run

From the repo root. Downloads about 1.5 GB plus the genome; the analyses take about 5 minutes on 32 cores after the window tables are built.

```bash
pixi install --manifest-path dependencies/cnn/pixi.toml
PX="pixi run --manifest-path dependencies/cnn/pixi.toml"
$PX bash src/flank_seeds/fetch_data.sh
$PX python3 src/cnn/build_mre150.py --src-dir data/mirbench_v7 \
    --genome data/external/genome/Homo_sapiens.GRCh38.dna.primary_assembly.fa     # 1. window tables -> data/mre150
$PX python3 src/flank_seeds/flank_stats.py                                        # 2. analyses
$PX python3 src/flank_seeds/site_type_distance.py
$PX python3 src/flank_seeds/readouts.py
$PX python3 src/flank_seeds/check_expected.py                                     # 3. compare
```

Inputs are the miRBench v7 tables (Zenodo 10.5281/zenodo.20540907), Ensembl GRCh38 release 105 and processed tables
(Zenodo 10.5281/zenodo.24503913). How the processed tables were made from GEO is in `REPRODUCE_MRESEEKER.md` of
https://github.com/RafailTn/Hybridetector_pipeline.

## Results

**Enrichment.** Non-canonical rows (no 7mer2-8 or 6mer2-7 in the 50 nt) with a 6mer or offset-6mer in the flanks:

| set | positives | negatives |
|---|---|---|
| Manakov train | 18.9% | 5.0% |
| Manakov test | 18.5% | 4.9% |
| Manakov leftout | 16.9% | 4.4% |
| HSPC | 12.9% | 4.6% |
| Kasumi-1 | 12.2% | 4.8% |
| SUM159PT | 10.4% | 5.2% |
| SAEC | 8.6% | 4.8% |

On the Manakov test set, flank seeds of seed-less positives are about 10 times as common as in negatives within
0-4 nt of the window edge.

**miRNA specificity.** Share of positives over share of negatives with a site 1-50 nt outside the window (Manakov test +
400k train rows), for the paired miRNA and for the control miRNA:

| site | 5' paired / control | 3' paired / control |
|---|---|---|
| 8mer | 8.8 / 1.2 | 16.7 / 1.2 |
| 7mer-m8 | 4.3 / 1.3 | 5.8 / 1.1 |
| 7mer-A1 | 2.9 / 1.1 | 4.4 / 1.1 |
| 6mer | 1.7 / 1.1 | 2.1 / 1.1 |
| offset-6mer | 1.5 / 1.1 | 1.7 / 1.0 |

This table covers all rows, with or without a seed in the 50 nt.

**Binding.** Sites grouped by the innermost window holding a seed:

| seed in | occupancy response, log2 (95% CI) | same-species share (95% CI) |
|---|---|---|
| 50-nt core | 1.30 (1.25-1.35) | 90.0% (89.5-90.5) |
| ±50 nt flank only | 1.24 (1.14-1.32) | 86.6% (85.6-87.6) |
| 51-125 nt out only | 0.71 (0.54-0.82) | 80.1% (78.4-81.8) |
| none in 300 nt | 0.19 (0.13-0.23) | 77.6% (76.9-78.2) |

## Limits

- These are group results. They do not show that each flank-seed row is a real site: about 5% of negatives have a flank
  seed too, so part of the positives' flank seeds is chance.
- The occupancy readout covers two miRNAs (miR-1, miR-124) and the mixing readout HEK293T/C9 lysates.
- `occupancy.tsv` `median_gain` holds a library offset; use `resp`, which subtracts endogenous sites of the same stratum
  and defining library.
- `flank_stats.py` and `readouts.py` use different rules for a seed in the 50 nt: 7mer2-8/6mer2-7, against any canonical
  class including offset-6mer.
