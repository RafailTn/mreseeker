/* duplex.js — decode the miRNA/MRE duplex a prediction relied on.
 *
 * A faithful port of src/training/cnn/duplex_decode.py and the binding-type cascade in
 * src/training/cnn/binding_types.py, for one pair at a time (the Python version batches).
 * Numbers, tables and tie-breaks are deliberately identical: the Python side is the
 * reference, and a divergence here would show up as a different duplex for the same
 * window with nothing on screen to say which was right.
 *
 * The model never outputs a structure. It scores a 30x50 pairing matrix; an attribution
 * map over that matrix says which CELLS mattered but not which miRNA base pairs with
 * which target base. decodeDuplex turns the map into an explicit duplex by local
 * alignment: both strands are stored 5'->3', so a helix runs along an anti-diagonal and
 * the pair after (i, j) is (i+1, j-1). Each cell scores chemistry (G.C > A.U > G.U >
 * mismatch) plus lam x the cell's attribution, normalised by the pair's max |attribution|
 * so lam is scale-free. lam = 0 gives a pure-sequence duplex with no model input.
 *
 * Export: decodeDuplex, classifyDuplex.
 */

export const MAX_MIRNA = 30;
export const MRE_LEN = 50;

export const KIND_NONE = 0, KIND_WC = 1, KIND_GU = 2, KIND_MM = 3, KIND_BULGE = 4;

const NEG = -1e9;
const GAP_OPEN = 5.0;
const GAP_EXTEND = 1.5;
export const DEFAULT_LAMBDA = 3.0;

const NUC = { A: 0, C: 1, G: 2, U: 3 };
// "N" at index 4 on purpose. duplex_decode.render_duplex uses a 4-letter alphabet and
// raises IndexError if a pad index reaches it, which happens when a sequence has an
// interior or leading non-ACGU base -- reachable here, since a user can paste one. The
// decode itself is unaffected (index 4 scores NEG and is never paired); this only keeps
// the diagram from throwing.
const NT = "ACGUN";

// Chemistry term, [mirna_nt][mre_nt], A=0 C=1 G=2 U=3, pad=4. Mismatches cost rather
// than score 0, so the local alignment does not wander through unpaired stretches.
const CHEM = (() => {
  const t = Array.from({ length: 5 }, () => new Float64Array(5).fill(-3.0));
  const pairs = [["A","U",2.0],["U","A",2.0],["G","C",3.0],["C","G",3.0],["G","U",1.0],["U","G",1.0]];
  for (const [a, b, v] of pairs) t[NUC[a]][NUC[b]] = v;
  for (let k = 0; k < 5; k++) { t[4][k] = NEG; t[k][4] = NEG; }
  return t;
})();

const WC = (() => {
  const t = Array.from({ length: 5 }, () => new Uint8Array(5));
  for (const [a, b] of [["A","U"],["U","A"],["G","C"],["C","G"]]) t[NUC[a]][NUC[b]] = 1;
  return t;
})();
const GU = (() => {
  const t = Array.from({ length: 5 }, () => new Uint8Array(5));
  for (const [a, b] of [["G","U"],["U","G"]]) t[NUC[a]][NUC[b]] = 1;
  return t;
})();

const FROM_START = 0, FROM_H = 1, FROM_E = 2, FROM_F = 3;

/**
 * Decode one duplex.
 * @param {Int32Array|number[]} mi  miRNA indices, length MAX_MIRNA
 * @param {Int32Array|number[]} ti  MRE indices, length MRE_LEN
 * @param {Float64Array|number[][]} attr  MAX_MIRNA x MRE_LEN attribution, or null for lam 0
 * @param {number} lam
 * @returns {{mreJ: Int16Array, kind: Int8Array, tbulge: Uint8Array, score: number}}
 *   mreJ[i] = MRE index opposite miRNA i, -1 if none. These three arrays fully
 *   describe the duplex; nothing else is needed to redraw it.
 */
export function decodeDuplex(mi, ti, attr, lam = DEFAULT_LAMBDA) {
  const M = MAX_MIRNA, N = MRE_LEN;

  // Scale-free attribution: divide by the pair's max |attr| as the Python does.
  let scale = 0;
  if (attr && lam !== 0) {
    for (let i = 0; i < M; i++) for (let j = 0; j < N; j++) {
      const v = Math.abs(attr[i][j]);
      if (v > scale) scale = v;
    }
  }
  if (scale === 0) scale = 1.0;

  // S[i][r], with column r <-> MRE j = N-1-r: reversing the target turns the
  // anti-diagonal helix into an ordinary alignment diagonal.
  const S = [], valid = [];
  for (let i = 0; i < M; i++) {
    const row = new Float64Array(N), vrow = new Uint8Array(N);
    for (let r = 0; r < N; r++) {
      const j = N - 1 - r;
      let s = CHEM[mi[i]][ti[j]];
      if (attr && lam !== 0) s += lam * attr[i][j] / scale;
      row[r] = s;
      vrow[r] = s > NEG / 2 ? 1 : 0;
    }
    S.push(row); valid.push(vrow);
  }

  const W = N + 1;
  const H = new Float64Array((M + 1) * W);
  const E = new Float64Array((M + 1) * W).fill(NEG);
  const F = new Float64Array((M + 1) * W).fill(NEG);
  const tH = new Int8Array((M + 1) * W);
  const tE = new Int8Array((M + 1) * W);
  const tF = new Int8Array((M + 1) * W);

  for (let i = 1; i <= M; i++) {
    for (let r = 1; r <= W - 1; r++) {
      const ok = valid[i - 1][r - 1] === 1;
      const at = i * W + r;

      // target bulge: target base r skipped, miRNA stays at i
      const eOpen = H[i * W + (r - 1)] - GAP_OPEN;
      const eExt = E[i * W + (r - 1)] - GAP_EXTEND;
      E[at] = ok ? Math.max(eOpen, eExt) : NEG;
      tE[at] = eOpen >= eExt ? FROM_H : FROM_E;

      // miRNA bulge: miRNA base i skipped, target stays at r
      const fOpen = H[(i - 1) * W + r] - GAP_OPEN;
      const fExt = F[(i - 1) * W + r] - GAP_EXTEND;
      F[at] = ok ? Math.max(fOpen, fExt) : NEG;
      tF[at] = fOpen >= fExt ? FROM_H : FROM_F;

      // pair / mismatch on the diagonal; a local alignment may restart at 0
      const d = (i - 1) * W + (r - 1);
      const prev = [0, H[d], E[d], F[d]];
      let arg = 0;
      for (let k = 1; k < 4; k++) if (prev[k] > prev[arg]) arg = k;
      H[at] = ok ? prev[arg] + S[i - 1][r - 1] : NEG;
      tH[at] = arg;
    }
  }

  const mreJ = new Int16Array(M).fill(-1);
  const kind = new Int8Array(M);
  const tbulge = new Uint8Array(N);

  let best = -Infinity, bi = 0, br = 0;
  for (let i = 0; i <= M; i++) for (let r = 0; r < W; r++) {
    const v = H[i * W + r];
    if (v > best) { best = v; bi = i; br = r; }
  }
  if (best <= 0) return { mreJ, kind, tbulge, score: best };

  let i = bi, r = br, state = FROM_H;
  while (i > 0 && r > 0) {
    const at = i * W + r;
    if (state === FROM_H) {
      const a = mi[i - 1], c = ti[N - r];
      mreJ[i - 1] = N - r;
      kind[i - 1] = WC[a][c] ? KIND_WC : GU[a][c] ? KIND_GU : KIND_MM;
      state = tH[at];
      i -= 1; r -= 1;
      if (state === FROM_START) break;
    } else if (state === FROM_E) {
      tbulge[N - r] = 1;
      state = tE[at];
      r -= 1;
    } else {
      kind[i - 1] = KIND_BULGE;
      state = tF[at];
      i -= 1;
    }
  }
  return { mreJ, kind, tbulge, score: best };
}

/* ------------------------------------------------------- binding-type label */

function maxConsec(flags, lo, hi) {
  let best = 0, cur = 0;
  for (let i = lo; i < hi; i++) { cur = flags[i] ? cur + 1 : 0; if (cur > best) best = cur; }
  return best;
}

/** Target base opposite miRNA position 1 (4 if position 2 is unpaired). */
function t1Base(ti, mreJ, kind) {
  if (kind[1] !== KIND_WC && kind[1] !== KIND_GU) return 4;
  const j = mreJ[1] + 1;
  return j < ti.length ? ti[j] : 4;
}

function seedBulge(mreJ, kind, tbulge) {
  for (let i = 1; i < 8; i++) if (kind[i] === KIND_BULGE) return true;
  const js = [];
  for (let i = 1; i < 8; i++) if (mreJ[i] >= 0) js.push(mreJ[i]);
  if (js.length < 2) return false;
  const lo = Math.min(...js), hi = Math.max(...js);
  for (let j = lo; j <= hi; j++) if (tbulge[j]) return true;
  return false;
}

/** Binding type of a decoded duplex. Port of binding_types._classify_from_features. */
export function classifyDuplex(mi, ti, mreJ, kind, tbulge) {
  let miLen = 0;
  for (let i = 0; i < MAX_MIRNA; i++) if (mi[i] !== 4) miLen++;

  const pWC = [], pGU = [], anyPair = [];
  for (let i = 0; i < MAX_MIRNA; i++) {
    pWC.push(kind[i] === KIND_WC);
    pGU.push(kind[i] === KIND_GU);
    anyPair.push(kind[i] === KIND_WC || kind[i] === KIND_GU);
  }

  let startMatch = 99;
  for (let i = 0; i < miLen; i++) if (anyPair[i]) { startMatch = i + 1; break; }

  let total19 = 0;
  for (let i = 0; i < 9; i++) if (anyPair[i]) total19++;
  let guInSeed = 0;
  for (let i = 1; i < 8; i++) if (pGU[i]) guInSeed++;
  let eff3 = 0;
  for (let i = 8; i < miLen; i++) if (pWC[i]) eff3++;

  const consec = maxConsec(anyPair, 1, 8);
  const consecCentered = maxConsec(anyPair, 4, 16);
  const t1A = t1Base(ti, mreJ, kind) === NUC.A && startMatch <= 2;

  let btype;
  if (total19 === 9) btype = "9mer";
  else if (consec >= 5 && startMatch < 4) btype = `${consec}mer`;
  else btype = "seedless";

  if (btype === "seedless") {
    if (consecCentered >= 8) btype = "centered";
    else if (startMatch >= 13) btype = "3prime";
    else if (eff3 >= 6) btype = "3prime.compensatory";
    else btype = "seedless";
  } else {
    if ((btype === "8mer" || btype === "7mer") && t1A) btype = "8mer1A";
    else if (btype === "6mer") {
      if (startMatch === 3) btype = "offset6mer";
      else if (t1A) btype = "7mer1A";
    }
    if (btype.includes("mer")) {
      if (guInSeed > 0) btype += ".GU";
      if (eff3 >= 3) btype += ".3prime";
    }
  }
  if (seedBulge(mreJ, kind, tbulge)) btype += ".bulge";
  return btype;
}

/* Note: an ASCII duplex diagram (duplex_decode.render_duplex) is deliberately NOT ported.
 * The page shows the binding-type label and highlights the paired span instead, because
 * the forward-only attribution the browser can compute does not reproduce the Python IG
 * duplex closely enough to present as the model's own explanation -- 67% identical
 * overall and 58% on seed-less windows (see src/webapp/README.md). A diagram invites more
 * trust than that supports. The decode itself is exact against Python, so a diagram can
 * be added later if a faithful in-browser attribution becomes available.
 */
