# `src/webapp/` — the in-browser target scan

Build scripts for the page deployed at **https://rafailtn.github.io/mreseeker/**. The page
itself is `docs/`, which is what GitHub Pages serves; this directory only builds into it.

A single page that scans a human gene's 3'UTR for MRESeeker target sites with no server
and no install: `cnn_checkpoints/mreseeker.pt` is exported to ONNX and runs client-side
through onnxruntime-web. The user picks a miRNA (miRBase name or pasted mature sequence)
and a gene (symbol, ENSG or MANE transcript id); the page tiles that gene's 3'UTR into
50-nt windows, scores every one, and reports the peaks.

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
therefore takes a miRNA, and reports canonical seed matches (ported from
`src/viral/sites.py`) as a separate, clearly-labelled column so a reader can see whether a
high score rests on a seed or not.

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

# 2. GENCODE + hg38 -> packed 3'UTR database
python3 src/webapp/build_utr_db.py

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
writes every probability to `public/data/expected.json`. The page's **Run self-test**
button re-scores those windows in the browser from the packed database and reports the
largest disagreement. Float32 rounding alone lands near 1e-7; the test fails above 1e-4.
`build_utr_db.py` separately asserts that every packed 3'UTR round-trips byte-for-byte
against the genome.

## Layout

```
src/webapp/
  fetch_vendor.sh    npm            -> docs/vendor/{ort.wasm.min.js,*.wasm}
  build_utr_db.py    GENCODE + hg38 -> docs/data/{utr3.bin,genes.json,mirnas.json}
  export_onnx.py     mreseeker.pt   -> docs/mreseeker.onnx
  make_expected.py   predict_cnn.py -> docs/data/expected.json
docs/                the served site
  .nojekyll          keeps Jekyll from dropping vendor/
  index.html         UI
  app.js             input handling, score track, hits table
  scan-worker.js     ONNX session, unpacking, tiling, encoding, seed calling
  vendor/            onnxruntime-web 1.31.1 (see docs/vendor/README.md)
```

Served payload is about 26 MB: the onnxruntime wasm binary (14.8 MB), the 3'UTR blob
(8.5 MB), the gene index (1.3 MB) and the model (2.3 MB). Cached after the first visit.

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
