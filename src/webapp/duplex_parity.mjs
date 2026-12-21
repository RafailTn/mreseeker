import { readFileSync } from "fs";
import { decodeDuplex, classifyDuplex } from "../../docs/duplex.js";

// Compare docs/duplex.js against the reference dumped by duplex_parity.py.
// Exit non-zero on any mismatch, so this can gate a rebuild of docs/.
const cases = JSON.parse(readFileSync(process.argv[2], "utf8"));
let n = 0;
for (const [idx, c] of cases.entries()) {
  const { mreJ, kind, tbulge, score } = decodeDuplex(c.mi, c.ti, c.attr, c.lam);
  const dOK = c.mre_j.every((v, i) => v === mreJ[i]) && c.kind.every((v, i) => v === kind[i])
           && c.tbulge.every((v, i) => v === tbulge[i]);
  if (dOK) continue;
  n++;
  const dj = c.mre_j.map((v, i) => v !== mreJ[i] ? `i=${i} py=${v} js=${mreJ[i]}` : null).filter(Boolean);
  const dk = c.kind.map((v, i) => v !== kind[i] ? `i=${i} py=${v} js=${kind[i]}` : null).filter(Boolean);
  const dt = c.tbulge.map((v, i) => v !== tbulge[i] ? `j=${i} py=${v} js=${tbulge[i]}` : null).filter(Boolean);
  console.log(`case ${idx}: lam=${c.lam}  H*=${score.toFixed(12)}`);
  console.log(`  mre_j diffs (${dj.length}): ${dj.slice(0,6).join(", ")}`);
  console.log(`  kind  diffs (${dk.length}): ${dk.slice(0,6).join(", ")}`);
  console.log(`  tbulge diffs (${dt.length}): ${dt.slice(0,6).join(", ")}`);
  console.log(`  label py=${c.label} js=${classifyDuplex(c.mi, c.ti, mreJ, kind, tbulge)}`);
  const attrMax = Math.max(...c.attr.flat().map(Math.abs));
  console.log(`  max|attr|=${attrMax}`);
}
let labelBad = 0;
for (const c of cases) {
  const { mreJ, kind, tbulge } = decodeDuplex(c.mi, c.ti, c.attr, c.lam);
  if (classifyDuplex(c.mi, c.ti, mreJ, kind, tbulge) !== c.label) labelBad++;
}
console.log(`\ncases: ${cases.length}`);
console.log(`  decode mismatches (mre_j, kind, tbulge): ${n}`);
console.log(`  binding-type label mismatches:           ${labelBad}`);
process.exit(n === 0 && labelBad === 0 ? 0 : 1);
