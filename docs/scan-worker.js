/* scan-worker.js — MRESeeker inference off the main thread.
 *
 * Owns everything that must agree with the Python pipeline:
 *   unpack2bit  <- src/webapp/build_utr_db.py:pack2bit
 *   tile        <- src/viral/eval_transcript.py:tile
 *   encode      <- src/training/cnn/cnn_branches_mreseeker.py:_encode_seqs
 *   decodeDuplex <- src/training/cnn/duplex_decode.py (in duplex.js)
 * Change any of them and run the page's self-test, which scores the same pairs the
 * repo scored with predict_cnn.py and reports the largest disagreement.
 */

// The BUNDLED ESM build, which embeds the WebAssembly loader glue. The plain
// ort.wasm.min.js build does not: it resolves the glue with a dynamic import at
// startup, and that import is relative to the page, not to the runtime, so it asks the
// site root for ort-wasm-simd-threaded.mjs and dies with "no available backend found"
// when nothing is there. The bundle returns its embedded copy instead.
//
// Do NOT set env.wasm.wasmPaths.mjs. The loader reads
//     o = io && !(r || t)        // io = the embedded glue, r = wasmPaths.mjs
//     if (o) return [void 0, io];
// so naming an mjs path switches the embedded copy OFF and takes the dynamic-import
// branch instead -- where the specifier is resolved against the bundle's own URL, i.e.
// vendor/, turning "vendor/ort-wasm-simd-threaded.mjs" into vendor/vendor/... and 404ing.
// The glue is still vendored beside the runtime, which is the default location the
// fallback would compute on its own; it is just never named here.
import * as ort from "./vendor/ort.wasm.bundle.min.js";
import { decodeDuplex, classifyDuplex, KIND_WC, KIND_GU, KIND_MM, KIND_BULGE }
  from "./duplex.js";

// Single-threaded: neither GitHub Pages nor the artifact frame is cross-origin isolated,
// so SharedArrayBuffer -- and with it the threaded wasm path -- is unavailable. The
// explicit object form of wasmPaths pins the exact files we ship rather than letting
// onnxruntime derive names and locations we may not have.
ort.env.wasm.numThreads = 1;
ort.env.wasm.simd = true;
ort.env.wasm.proxy = false;
// Absolute, and resolved against this worker rather than against whatever page loaded
// it, so the engine is found whether the page sits at the site root or in a subpath.
ort.env.wasm.wasmPaths = {
  wasm: new URL("./vendor/ort-wasm-simd-threaded.wasm", import.meta.url).href,
};
ort.env.logLevel = "error";

const WIN = 50;          // model MRE length
const MAX_MIRNA = 30;    // model miRNA length
const PAD = 4;           // index for unknown/padding; maps to an all-zero pairing row

let session = null, genes = null, mirnas = null, blob = null, expected = null;
let symIndex = null;     // upper-case symbol/ENSG/ENST -> row in genes

function post(type, payload) { self.postMessage({ type, ...payload }); }

/** True when the published index carries CDS boundaries, i.e. a whole-mRNA build. */
function hasRegions() {
  return !!(genes && genes.cds_start && genes.cds_end);
}

/** Blob file stem named by the index; "utr3" for an index written before the field. */
function blobStem() {
  return String((genes && genes.blob) || "utr3.bin").replace(/\.bin$/, "");
}

/* ---------------------------------------------------------------- loading */

async function fetchJSON(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.json();
}

/** The published index, preferring the whole-mRNA build when one is deployed.
 *
 * build_utr_db.py writes transcripts.json for --region transcript and genes.json for
 * --region utr3, under deliberately different names so both can sit in data/ at once.
 * Trying the wider one first means dropping in tx.bin + transcripts.json switches the app
 * over with no code change, and removing them switches it back.
 */
async function loadIndex() {
  try {
    const r = await fetch("data/transcripts.json");
    if (r.ok) return await r.json();
  } catch (e) { /* fall through to the 3'UTR index */ }
  return fetchJSON("data/genes.json");
}

async function load() {
  post("progress", { stage: "Loading gene database" });
  genes = await loadIndex();
  post("progress", { stage: "Loading miRBase table" });
  mirnas = (await fetchJSON("data/mirnas.json")).mirna;
  post("progress", { stage: hasRegions() ? "Loading transcript sequences"
                                         : "Loading 3'UTR sequences" });
  blob = await loadBlob(expectedBlobBytes());
  post("progress", { stage: "Starting the model" });
  session = await ort.InferenceSession.create(await loadModelBytes(), {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  try { expected = await fetchJSON("data/expected.json"); } catch (e) { expected = null; }

  symIndex = new Map();
  for (let i = 0; i < genes.symbol.length; i++) {
    symIndex.set(genes.symbol[i].toUpperCase(), i);
    symIndex.set(genes.ensg[i].toUpperCase(), i);
    symIndex.set(genes.enst[i].toUpperCase(), i);
  }
  post("ready", {
    nGenes: genes.symbol.length,
    nMirnas: Object.keys(mirnas).length,
    annotation: genes.annotation,
    transcriptSet: genes.transcript_set,
    // "utr3" or "transcript"; an index predating the region field is a 3'UTR build.
    scanRegion: genes.region || "utr3",
    hasRegions: hasRegions(),
    hasExpected: !!expected,
    mirnaNames: Object.keys(mirnas),
    symbols: genes.symbol,
  });
}

/* ---------------------------------------------------------- two-host loading
 *
 * GitHub Pages serves every extension, so it gets the raw `.bin` and `.onnx` (8.5 + 2.3
 * MB). The claude.ai artifact host serves a fixed list that includes neither, so there
 * the same page falls back to the base64 `.txt` copies (11.3 + 3.1 MB).
 *
 * The fallback cannot be triggered by `!r.ok` alone. A host that answers an unknown path
 * with its own index.html returns HTTP 200, and those bytes would unpack into plausible
 * nucleotides and score without complaint. So each raw load is checked against something
 * only the real file satisfies: the blob against the exact byte count the gene index
 * implies, the graph against the protobuf field header every ONNX file starts with.
 */

/** Byte length utr3.bin must have, derived from the gene index itself. */
function expectedBlobBytes() {
  let maxEnd = 0;
  for (let i = 0; i < genes.offset.length; i++) {
    const end = genes.offset[i] + genes.length[i];
    if (end > maxEnd) maxEnd = end;
  }
  return Math.ceil(maxEnd / 4);
}

async function loadBlob(wantBytes) {
  const stem = blobStem();                      // "utr3" or "tx", per the index
  try {
    const r = await fetch(`data/${stem}.bin`);
    if (r.ok) {
      const buf = new Uint8Array(await r.arrayBuffer());
      if (buf.length === wantBytes) return buf;
      console.warn(`${stem}.bin is ${buf.length} bytes, expected ${wantBytes}; using base64.`);
    }
  } catch (e) { /* fall through to the base64 copy */ }

  const r2 = await fetch(`data/${stem}.b64.txt`);
  if (!r2.ok) throw new Error(
    `Could not load the sequences: data/${stem}.bin failed its size check and ` +
    `data/${stem}.b64.txt returned HTTP ${r2.status}.`);
  const buf = b64ToBytes((await r2.text()).trim());
  if (buf.length !== wantBytes) throw new Error(
    `data/${stem}.b64.txt decoded to ${buf.length} bytes, expected ${wantBytes}. ` +
    `The sequence database and the gene index are from different builds.`);
  return buf;
}

async function loadModelBytes() {
  try {
    const r = await fetch("mreseeker.onnx");
    if (r.ok) {
      const buf = new Uint8Array(await r.arrayBuffer());
      // Every ONNX file opens with protobuf field 1 (ir_version), varint: tag byte 0x08.
      // An HTML error page served at 200 starts with '<' (0x3C).
      if (buf.length > 1024 && buf[0] === 0x08) return buf;
      console.warn("mreseeker.onnx is not an ONNX graph; using base64.");
    }
  } catch (e) { /* fall through to the base64 copy */ }

  const r2 = await fetch("mreseeker.onnx.b64.txt");
  if (!r2.ok) throw new Error(
    `Could not load the model: mreseeker.onnx was not served as an ONNX graph and ` +
    `mreseeker.onnx.b64.txt returned HTTP ${r2.status}.`);
  return b64ToBytes((await r2.text()).trim());
}

/* ------------------------------------------------------------- sequence IO */

/** Decode base64 to bytes in slices, so no single intermediate string is 11 MB wide. */
function b64ToBytes(b64) {
  const CH = 4 * 65536;                 // multiple of 4: never split a base64 quartet
  const parts = [];
  let total = 0;
  for (let i = 0; i < b64.length; i += CH) {
    const bin = atob(b64.substr(i, CH));
    const u = new Uint8Array(bin.length);
    for (let k = 0; k < bin.length; k++) u[k] = bin.charCodeAt(k);
    parts.push(u);
    total += u.length;
  }
  const out = new Uint8Array(total);
  let off = 0;
  for (const u of parts) { out.set(u, off); off += u.length; }
  return out;
}

/** Unpack `length` bases starting at nucleotide `off` of the 2-bit blob. */
function unpack2bit(off, length) {
  const out = new Uint8Array(length);
  const A = 65, C = 67, G = 71, T = 84, LUT = [A, C, G, T];
  for (let k = 0; k < length; k++) {
    const i = off + k;
    out[k] = LUT[(blob[i >> 2] >> (6 - 2 * (i & 3))) & 3];
  }
  return String.fromCharCode.apply(null, out);
}

/** Restore the N runs recorded for this transcript (2-bit cannot encode N). */
function withNs(seq, enst) {
  const runs = genes.n_runs && genes.n_runs[enst];
  if (!runs || !runs.length) return seq;
  const a = seq.split("");
  for (const [s, L] of runs) for (let k = s; k < s + L; k++) a[k] = "N";
  return a.join("");
}

function getGene(query) {
  const i = symIndex.get(String(query).trim().toUpperCase().split(".")[0]);
  if (i === undefined) return null;
  return {
    row: i, symbol: genes.symbol[i], ensg: genes.ensg[i], enst: genes.enst[i],
    chrom: genes.chrom[i], strand: genes.strand[i], length: genes.length[i],
    seq: withNs(unpack2bit(genes.offset[i], genes.length[i]), genes.enst[i]),
    // Absent in a 3'UTR-only build, in which case every window is 3'UTR by construction.
    cdsStart: genes.cds_start ? genes.cds_start[i] : null,
    cdsEnd: genes.cds_end ? genes.cds_end[i] : null,
  };
}

/* --------------------------------------------------------------- regions
 *
 * Only meaningful for a whole-mRNA build. Boundaries come from the index as 0-based
 * half-open transcript coordinates, so the three regions are [0, cdsStart),
 * [cdsStart, cdsEnd) and [cdsEnd, length).
 *
 * Note the stop codon sits on the 3'UTR side of cdsEnd: GENCODE carries stop_codon as a
 * feature separate from CDS, and build_utr_db.py keeps the boundary consistent with the
 * repo's own utr3() -- which is the same 3'UTR the 3'UTR-only build has always scanned.
 * So the first three bases of a 3'UTR are a stop codon, and a CDS length measured here is
 * three shorter than RefSeq's.
 *
 * A 50-nt window is not obliged to sit inside one region. Rather than forcing a straddling
 * window into whichever region holds its midpoint -- an arbitrary call that would silently
 * file CDS sequence under 3'UTR -- the label names every region the window touches, and
 * `spans` says it touched more than one.
 */
const REGION_5 = "5'UTR", REGION_CDS = "CDS", REGION_3 = "3'UTR";

function regionOf(lo, hi, cdsStart, cdsEnd) {
  if (cdsStart === null || cdsEnd === null) {
    return { region: REGION_3, spans: false, parts: [[REGION_3, hi - lo]] };
  }
  const parts = [];
  const cut = (a, b, name) => {
    const n = Math.min(hi, b) - Math.max(lo, a);
    if (n > 0) parts.push([name, n]);
  };
  cut(0, cdsStart, REGION_5);
  cut(cdsStart, cdsEnd, REGION_CDS);
  cut(cdsEnd, Infinity, REGION_3);
  return {
    region: parts.map((p) => p[0]).join(" / "),
    spans: parts.length > 1,
    parts,
  };
}

/** Window start offsets. Identical to eval_transcript.py:tile, final flush window included. */
function tile(len, stride) {
  if (len < WIN) return [];
  const starts = [];
  for (let s = 0; s + WIN <= len; s += stride) starts.push(s);
  if (starts[starts.length - 1] !== len - WIN) starts.push(len - WIN);
  return starts;
}

/** A=0 C=1 G=2 U/T=3, everything else PAD; left-aligned, truncated, pad-filled. */
function encodeInto(arr, base, seq, length) {
  for (let j = 0; j < length; j++) arr[base + j] = PAD;
  const n = Math.min(seq.length, length);
  for (let j = 0; j < n; j++) {
    const c = seq.charCodeAt(j);
    let v = PAD;
    if (c === 65 || c === 97) v = 0;                      // A a
    else if (c === 67 || c === 99) v = 1;                 // C c
    else if (c === 71 || c === 103) v = 2;                // G g
    else if (c === 85 || c === 117 || c === 84 || c === 116) v = 3;  // U u T t
    arr[base + j] = v;
  }
}

/* ------------------------------------------------------------------ scoring */

async function scoreWindows(mirnaSeq, seq, starts, onProgress) {
  const probs = new Float32Array(starts.length);
  const CHUNK = 256;
  for (let c = 0; c < starts.length; c += CHUNK) {
    const n = Math.min(CHUNK, starts.length - c);
    const mi = new Int32Array(n * MAX_MIRNA);
    const ti = new Int32Array(n * WIN);
    encodeInto(mi, 0, mirnaSeq, MAX_MIRNA);
    for (let k = 1; k < n; k++) mi.copyWithin(k * MAX_MIRNA, 0, MAX_MIRNA);
    for (let k = 0; k < n; k++) {
      encodeInto(ti, k * WIN, seq.substr(starts[c + k], WIN), WIN);
    }
    const out = await session.run({
      mirna_idx: new ort.Tensor("int32", mi, [n, MAX_MIRNA]),
      mre_idx: new ort.Tensor("int32", ti, [n, WIN]),
    });
    const p = out.prob.data;
    for (let k = 0; k < n; k++) probs[c + k] = p[k];
    if (onProgress) onProgress(Math.min(c + n, starts.length), starts.length);
  }
  return probs;
}

/* ------------------------------------------------------------------- duplex
 *
 * Replaces the canonical-seed string match that used to label each hit. Instead of asking
 * whether a 6-to-8-mer of the reverse-complemented seed occurs in the window, this decodes
 * the actual duplex -- which miRNA base pairs with which target base, including G.U
 * wobbles, mismatches inside a helix, bulges, and 3' supplementary pairing that a seed
 * match cannot represent at all.
 *
 * Decoded at lam = 0: sequence and chemistry only, with no model attribution. The
 * attribution a browser can compute (forward-only per-cell occlusion) does not reproduce
 * the Python Integrated Gradients duplex closely enough to call it the model's own
 * explanation -- 67% identical overall, 58% on seed-less windows. So this is a pairing
 * prediction for the sequence pair, NOT a readout of what the network attended to, and the
 * UI must not imply otherwise. See src/webapp/README.md.
 *
 * The decode is exact against src/training/cnn/duplex_decode.py (see duplex.js).
 */

/** Decode one window's duplex and summarise it for the table. */
function duplexFor(mirnaSeq, windowSeq) {
  const mIdx = new Int32Array(MAX_MIRNA);
  const tIdx = new Int32Array(WIN);
  encodeInto(mIdx, 0, mirnaSeq, MAX_MIRNA);
  encodeInto(tIdx, 0, windowSeq, WIN);

  const { mreJ, kind, tbulge } = decodeDuplex(mIdx, tIdx, null, 0);
  const label = classifyDuplex(mIdx, tIdx, mreJ, kind, tbulge);

  // marks[j] carries the pair type of target base j, so the UI can colour each base
  // rather than underline one span: 0 unpaired, 1 WC, 2 G.U, 3 mismatch-in-helix.
  const marks = new Int8Array(WIN);
  let pairLo = -1, pairHi = -1;
  let nWC = 0, nGU = 0, nMM = 0, nBulge = 0, seedPaired = 0;

  for (let i = 0; i < MAX_MIRNA; i++) {
    if (kind[i] === KIND_BULGE) { nBulge++; continue; }
    const j = mreJ[i];
    if (j < 0) continue;
    marks[j] = kind[i];
    if (kind[i] === KIND_WC) nWC++;
    else if (kind[i] === KIND_GU) nGU++;
    else if (kind[i] === KIND_MM) nMM++;
    // seed = miRNA positions 2-8, i.e. 0-based 1..7
    if (i >= 1 && i <= 7 && (kind[i] === KIND_WC || kind[i] === KIND_GU)) seedPaired++;
    if (pairLo < 0 || j < pairLo) pairLo = j;
    if (j > pairHi) pairHi = j;
  }
  for (let j = 0; j < WIN; j++) if (tbulge[j]) nBulge++;

  return { duplex: label, marks: Array.from(marks), pairLo, pairHi,
           nWC, nGU, nMM, nBulge, seedPaired };
}

/* ------------------------------------------------------------- peak calling */

/** Local maxima at or above `threshold`, no two within `minSep` nt of each other. */
function peaks(starts, probs, threshold, minSep) {
  const order = Array.from(probs.keys()).sort((a, b) => probs[b] - probs[a]);
  const kept = [];
  for (const i of order) {
    if (probs[i] < threshold) break;
    if (kept.every((k) => Math.abs(starts[i] - starts[k]) >= minSep)) kept.push(i);
  }
  return kept.sort((a, b) => starts[a] - starts[b]);
}

/* ------------------------------------------------------------------ handlers */

async function scan({ mirnaName, mirnaSeq, geneQuery, stride, threshold }) {
  const g = getGene(geneQuery);
  if (!g) { post("error", { message: `No gene matching "${geneQuery}". Try a HGNC symbol (TP53), an Ensembl gene (ENSG00000141510) or a MANE transcript (ENST00000269305).` }); return; }
  const starts = tile(g.length, stride);
  if (!starts.length) { post("error", { message: `${g.symbol} has a ${g.length} nt ${hasRegions() ? "mRNA" : "3'UTR"}, shorter than the model's 50 nt window.` }); return; }

  const t0 = performance.now();
  const probs = await scoreWindows(mirnaSeq, g.seq, starts, (done, total) =>
    post("progress", { stage: `Scoring windows`, done, total }));
  const ms = performance.now() - t0;

  const idx = peaks(starts, probs, threshold, 25);
  const hits = idx.map((i) => {
    const lo = starts[i];
    const seq = g.seq.substr(lo, WIN);
    return Object.assign({ start: lo, prob: probs[i], seq },
                         regionOf(lo, lo + WIN, g.cdsStart, g.cdsEnd),
                         duplexFor(mirnaSeq, seq));
  }).sort((a, b) => b.prob - a.prob);

  let sum = 0, max = 0;
  for (const p of probs) { sum += p; if (p > max) max = p; }
  const sorted = Array.from(probs).sort((a, b) => a - b);

  post("result", {
    gene: { symbol: g.symbol, ensg: g.ensg, enst: g.enst, chrom: g.chrom,
            strand: g.strand, length: g.length,
            cdsStart: g.cdsStart, cdsEnd: g.cdsEnd },
    mirna: { name: mirnaName, seq: mirnaSeq },
    hasRegions: hasRegions(),
    stride, threshold, ms,
    starts: Array.from(starts), probs: Array.from(probs),
    median: sorted[sorted.length >> 1], mean: sum / probs.length, max,
    hits,
  });
}

/** Re-score the fixture the repo scored with predict_cnn.py and report the worst gap.
 *
 * No longer reachable from the UI -- the "Check against the repo" panel was removed, since
 * it asked an end user to audit the build. It is kept because the verification harness in
 * src/webapp/ drives this worker directly with { type: "selftest" }, which is how a new
 * build is checked against src/cnn/predict_cnn.py before release. Keep expected.json
 * published alongside the page, or this reports an error instead of running.
 */
async function selftest() {
  if (!expected) { post("error", { message: "expected.json is not published with this page, so the self-test cannot run." }); return; }
  const rows = [];
  let worst = 0;
  for (const pair of expected.pairs) {
    const g = getGene(pair.enst);
    const mseq = mirnas[pair.mirna] ? mirnas[pair.mirna][0] : null;
    if (!g || !mseq) { rows.push({ pair: `${pair.mirna} x ${pair.gene}`, status: "skipped", detail: "not in the published database" }); continue; }
    const utrOK = g.length === pair.utr_length;
    const probs = await scoreWindows(mseq, g.seq, pair.starts);
    let d = 0;
    for (let i = 0; i < pair.probs.length; i++) d = Math.max(d, Math.abs(probs[i] - pair.probs[i]));
    worst = Math.max(worst, d);
    rows.push({ pair: `${pair.mirna} x ${pair.gene}`, n: pair.probs.length,
                maxDiff: d, utrOK, status: (utrOK && d < 1e-4) ? "pass" : "FAIL" });
    post("progress", { stage: `Self-test: ${pair.mirna} x ${pair.gene}` });
  }
  post("selftest", { rows, worst, source: expected.source, checkpoint: expected.checkpoint });
}

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === "load") await load();
    else if (m.type === "scan") await scan(m);
    else if (m.type === "selftest") await selftest();
  } catch (err) {
    post("error", { message: String(err && err.message ? err.message : err) });
  }
};
