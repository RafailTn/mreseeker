# `src/webapp/` — the in-browser target scan

Build scripts for the page deployed at **https://rafailtn.github.io/mreseeker/**. The page
itself is `docs/`, which is what GitHub Pages serves; this directory only builds into it.

A single page that scans a human gene for MRESeeker target sites with no server and no
install: `cnn_checkpoints/mreseeker.pt` is exported to ONNX and runs client-side through
onnxruntime-web. The user picks a miRNA (miRBase name or pasted mature sequence) and a gene
(symbol, ENSG or MANE transcript id); the page tiles that gene into 50-nt windows, scores
every one, and reports the peaks.

## Two scan spaces, two buttons

The page offers **Scan 3′UTR** and **Scan transcript** side by side, and which buttons
appear is decided by the data published next to it, not by `app.js`:

| button | index | blob | what one sequence is |
|---|---|---|---|
| Scan 3′UTR | `data/genes.json` | `utr3.bin` (8.5 MB) | the MANE Select 3′UTR |
| Scan transcript | `data/transcripts.json` | `tx.bin` (17.8 MB) | the whole spliced mRNA |

`build_utr_db.py --region utr3` writes the first pair, `--region transcript` the second,
under deliberately different names so a transcript build cannot replace the 3′UTR data a
deployed page already points at. `scan-worker.js` loads whichever indexes it can and
reports them; a database that is not published gets no button, so the page ships with one
button or two and never with a control that can only say "not published".

Only the default database's sequences are fetched at startup. `tx.bin` is twice the size
of `utr3.bin`, and a visitor who only scans 3′UTRs should not pay for it, so it is fetched
on the first transcript scan — with a byte progress bar, since on the artifact host the
base64 copy is 23.7 MB — and kept for the rest of the session.

**What the transcript scan is and is not.** TargetScan and DIANA-microT both report against
one representative 3′UTR per gene, so the 3′UTR stays the primary button. The wider net is
defensible because this repo already measures the model inside coding sequence:
`results/viral_evaluation.csv` stratum `region_CDS` carries 7,594 of KSHV's 10,877
positives and 19,925 of EBV SNU719's 37,571, at twin AUC 0.803 and 0.794 against 0.852 in
the 3′UTR. **5′UTR windows are characterised by nothing at all** — no stratum covers them —
so the page labels every window's region, marks a window that straddles a boundary rather
than filing it under whichever region holds its midpoint, and says in the hits note that a
5′UTR score has never been measured against anything.

The stop codon falls on the 3′UTR side of `cds_end`, matching `transcripts.py:utr3()` and
therefore the 3′UTR the other button has always scanned; `build_utr_db.py` verifies that by
checking the packed mRNA from `cds_end` on against an independently derived `utr3_seq`,
base for base, and aborts on the first mismatch. A gene present in both builds has the same
3′UTR sequence in each, so a transcript hit past `cds_end` is a 3′UTR hit at
`start - cds_end`.

## Why these choices

**The reference does not ship.** `src/viral/eval_transcript.py` cuts its windows from hg38
(3.1 GB) using a GENCODE GTF (59 MB). `build_utr_db.py` precomputes the only slice the app
reads -- one transcript's 3'UTR per gene -- and 2-bit packs it to 8.5 MB, which downloads
once and then sits in the browser cache.

**MANE Select, not the longest isoform.** `eval_transcript.py` takes the longest 3'UTR per
gene, which is right for a benchmark that must not understate recall. A user asking about
"TP53" means the canonical transcript, so the app uses MANE Select and says so on screen.
The cost is 18,604 genes instead of 19,467, and no isoform choice.

**No seed-only mode.** The CNN consumes the full mature miRNA across a 30-slot input; a
7-mer seed would leave 23 positions as padding and the score would mean nothing. The page
therefore takes a miRNA.

## Pairing instead of a seed string match

Each reported peak carries a decoded duplex -- which miRNA base pairs with which target
base -- in place of the canonical seed match (`src/viral/sites.py`) the column used to
show. `docs/duplex.js` is a port of `src/training/cnn/duplex_decode.py`: a local
alignment along the anti-diagonal of the pairing matrix, with affine gaps, scoring
G.C > A.U > G.U and charging for mismatches.

A seed match answers one yes/no question: does a 6-to-8-mer of the reverse-complemented
seed occur in this window? It cannot show a G.U wobble, a bulged base, a mismatch inside
an otherwise good helix, or 3' supplementary pairing -- and it reports "none" for every
site that works by any of those. The published hcmv-miR-UL112-3p site in the MICB 3'UTR
is the case in point: string match `none`, decoded duplex `centered`, 19 Watson-Crick
pairs, 5 of 7 seed positions paired.

**It is decoded at `lam = 0`: sequence and chemistry only, with no model attribution.**
That is a deliberate retreat from what the decoder can do, and the reason is measured.

`decode_duplex` can be steered by an attribution map over the pairing matrix, which is
what makes it an explanation of a prediction rather than a pairing guess. The repo gets
that map from Integrated Gradients, which needs gradients; onnxruntime-web has no
autograd, so the only in-browser option is forward-only per-cell occlusion -- about 1500
extra forward passes per window, which is affordable. The question is whether it is
faithful. `eval_attribution.py` compares the two over 88 windows, stratified by seed
class:

| seed class | n | Pearson(IG, occlusion) | identical duplex | same label |
|---|---|---|---|---|
| 8mer | 3 | 0.965 | 66.7% | 100% |
| 7mer-m8 | 7 | 0.968 | 85.7% | 100% |
| 7mer-A1 | 10 | 0.968 | 90.0% | 100% |
| 6mer | 8 | 0.968 | 87.5% | 87.5% |
| none | 60 | 0.773 | 58.3% | 66.7% |
| **overall** | **88** | **0.835** (min 0.51) | **67.0%** | **76.1%** |

Occlusion tracks IG on canonical seed sites and comes apart on seed-less ones -- exactly
the windows where an explanation would carry the most weight, and, per this project's own
earlier analyses, where label artifacts concentrate. A decoded helix drawn on screen
invites far more trust than 67% agreement supports, so the page does not claim the duplex
is the model's reasoning. It says what it is: how these two strands can pair.

Attribution is not cosmetic here -- the IG duplex differs from the `lam = 0` duplex on 58%
of windows -- so this is a real loss, not a free simplification. If a faithful in-browser
attribution becomes available (a gradient-capable runtime, or an exported backward pass),
the decode is already exact and only the map would need swapping.

**The port is checked, not assumed.** `duplex_parity.py` dumps reference duplexes from the
Python for ~1000 (miRNA, window, attribution, lambda) combinations, including degenerate
sequences and random maps that drive the bulge and tie-break branches hard;
`duplex_parity.mjs` re-decodes them with `docs/duplex.js` and exits non-zero on any
difference. Current status: **0 mismatches in decode and in binding-type label.**

```sh
python3 src/webapp/duplex_parity.py /tmp/cases.json && node src/webapp/duplex_parity.mjs /tmp/cases.json
```

One deliberate divergence: `duplex_decode.render_duplex` raises `IndexError` on a sequence
whose padding is not trailing (a leading or interior `N`), which a pasted sequence can
produce. `docs/duplex.js` renders index 4 as `N`. The decode is unaffected either way.

## Deploying it

`docs/` is committed in full, runtime included, so GitHub Pages can serve it from a branch
without a build step. In **Settings → Pages**, set source "Deploy from a branch", branch
`gui-app`, folder `/docs`. The site appears at `https://<user>.github.io/mreseeker/` within
a minute or two.

`docs/.nojekyll` is load-bearing: GitHub runs Jekyll over a Pages branch by default, and
Jekyll **excludes a directory named `vendor/`**, which is exactly where onnxruntime lives.
Without that file the site deploys and then fails to start the model.

## Rebuilding it

Only needed when the checkpoint, the annotation or the page's own code changes.

```sh
# 0. onnxruntime-web into docs/vendor/ (checksum-verified, ~15 MB from npm)
src/webapp/fetch_vendor.sh

# 1. model -> ONNX, verified against PyTorch at four batch sizes
python3 src/webapp/export_onnx.py

# 2. GENCODE + hg38 -> packed sequence databases (both, for both buttons)
python3 src/webapp/build_utr_db.py                     # genes.json + utr3.bin
python3 src/webapp/build_utr_db.py --region transcript # transcripts.json + tx.bin

# 3. self-test fixture, scored through src/cnn/predict_cnn.py itself
python3 src/webapp/make_expected.py
```

Steps 1 and 3 need the `cnn` pixi environment; step 1 additionally needs `onnxruntime` to
verify (it exports without it, and says so). Step 2 needs `GENCODE_GTF` and the hg38
FASTA, as `src/viral/` does — which is the reason `docs/data/` is committed rather than
rebuilt on demand: no visitor to this repo has 3 GB of hg38, and CI would not fetch it.

## Running it locally

```sh
python3 -m http.server 8000 --directory docs
# then open http://localhost:8000/
```

Opening `docs/index.html` as a file **does not work**, and the failure is not obvious:
browsers refuse to start a Web Worker from a `file://` URL and block `fetch` of sibling
files as cross-origin. It needs an HTTP server, local or otherwise.

## What guards the port

The page reimplements four things in JavaScript that this repo does in Python: 2-bit
unpacking, window tiling (`eval_transcript.py:tile`), sequence encoding
(`cnn_branches_mreseeker._encode_seqs`) and seed-site calling (`sites.py:sites`). Any of
them could drift silently -- the page would score sequence that is not the sequence it
names, and look no different.

So `make_expected.py` scores seven (miRNA, gene) pairs, 592 windows, through
`src/cnn/predict_cnn.py:score_dataframe` -- the same function the command line uses -- and
writes every probability to `docs/data/expected.json`. `scan-worker.js` re-scores those
windows from the packed database on a `{ type: "selftest" }` message and reports the
largest disagreement. Float32 rounding alone lands near 1e-7; it fails above 1e-4. The
last run was 5.87e-07. `build_utr_db.py` separately asserts that every packed 3'UTR
round-trips byte-for-byte against the genome.

The check is **not exposed in the UI** -- asking a biologist to audit the build is not a
feature. It is driven from a harness instead: serve `docs/`, then import `scan-worker.js`
under Node with `self`, `postMessage`, `atob` and a base-URL-prefixing `fetch` defined,
post it `{ type: "load" }` and then `{ type: "selftest" }`, and read the `selftest`
message back. That exercises the real worker, the real ONNX graph and the real packed
database -- run it before publishing a rebuilt `docs/`.

## Layout

```
src/webapp/
  fetch_vendor.sh    npm            -> docs/vendor/{ort.wasm.min.js,*.wasm}
  build_utr_db.py    GENCODE + hg38 -> docs/data/{utr3.bin,genes.json,mirnas.json}
                     --region transcript -> docs/data/{tx.bin,transcripts.json}
  export_onnx.py     mreseeker.pt   -> docs/mreseeker.onnx
  make_expected.py   predict_cnn.py -> docs/data/expected.json
docs/                the served site
  .nojekyll          keeps Jekyll from dropping vendor/
  index.html         UI
  app.js             input handling, score track, hits table
  scan-worker.js     ONNX session, both sequence databases, tiling, encoding, duplex
  vendor/            onnxruntime-web 1.31.1 (see docs/vendor/README.md)
```

Served payload is about 28 MB up front: the onnxruntime wasm binary (14.8 MB), the 3'UTR
blob (8.5 MB), the two gene indexes (1.3 + 1.5 MB) and the model (2.3 MB). A transcript
scan adds `tx.bin` (17.8 MB) the first time it is used. Cached after the first visit.

## Two hosts, one page

`build_utr_db.py` and `export_onnx.py` each write their output twice: the raw bytes, and a
base64 `.txt` copy. GitHub Pages serves every extension and gets the raw files. The
claude.ai artifact host serves a fixed list of extensions that includes neither `.bin` nor
`.onnx`, so there the same page falls back to the base64 copies, at +33% transfer.

`scan-worker.js` tries the raw file first and falls back on failure — but **not** on
`!response.ok` alone. A host that answers an unknown path with its own `index.html`
returns HTTP 200, and those bytes would unpack into plausible-looking nucleotides and
score without complaint. So each raw load is checked against something only the real file
satisfies: the blob against the exact byte count the gene index implies, the graph against
the protobuf tag byte every ONNX file opens with. The base64 copies are gitignored, being
the same bytes as the files beside them.
