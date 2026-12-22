/* app.js — UI for the MRESeeker scan. All inference happens in scan-worker.js.
 *
 * Two scan spaces, one button each: the 3'UTR of the MANE Select transcript, and the whole
 * spliced mRNA. Which buttons appear is decided by what the worker reports as published,
 * not by this file -- a page shipping only data/genes.json shows the 3'UTR button alone,
 * exactly as before the transcript build existed.
 */
(function () {
  "use strict";

  var $ = function (id) { return document.getElementById(id); };
  // type: "module" -- scan-worker.js imports the onnxruntime ESM bundle.
  // The ?v= is a cache-buster: browsers hold on to worker scripts, and a stale worker
  // reports exactly the same failure as an unfixed one. Bump it when the worker changes.
  var worker = new Worker("scan-worker.js?v=6", { type: "module" });
  var mirnaNames = [], symbols = [], mirnaSet = null, ready = false, lastResult = null;
  var mirnaLoaded = null;      // resolves once data/mirnas.json is parsed
  var modes = [], defaultMode = "utr3", busy = false;

  /** The button that runs each scan space, in the order they appear in the column. */
  var BUTTON = { utr3: "run", tx: "runtx" };

  function modeInfo(id) {
    for (var i = 0; i < modes.length; i++) if (modes[i].id === id) return modes[i];
    return null;
  }

  /** Both buttons move together: a scan occupies the one worker, so neither can start. */
  function setBusy(on) {
    busy = on;
    Object.keys(BUTTON).forEach(function (id) {
      var b = $(BUTTON[id]);
      b.disabled = on || !ready || !modeInfo(id);
    });
  }

  /* ------------------------------------------------------------ miRNA input */

  var RNA_OK = /^[ACGUTacgut\s]+$/;

  /** What the miRNA box currently means: a miRBase name, a pasted sequence, or neither. */
  function readMirna() {
    var raw = $("mirna").value.trim();
    if (!raw) return { kind: "empty" };
    if (!mirnaSet) return { kind: "loading" };
    var cleaned = raw.replace(/\s+/g, "").toUpperCase();
    if (RNA_OK.test(raw) && cleaned.length >= 15 && !mirnaSet.has(raw)) {
      return { kind: "seq", name: "pasted sequence", seq: cleaned.replace(/T/g, "U") };
    }
    if (mirnaSet.has(raw)) return { kind: "name", name: raw, seq: mirnaSet.get(raw) };
    var hit = null;
    mirnaSet.forEach(function (seq, name) {
      if (!hit && name.toLowerCase() === raw.toLowerCase()) hit = { name: name, seq: seq };
    });
    if (hit) return { kind: "name", name: hit.name, seq: hit.seq };
    if (RNA_OK.test(raw) && cleaned.length >= 15) {
      return { kind: "seq", name: "pasted sequence", seq: cleaned.replace(/T/g, "U") };
    }
    return { kind: "bad", raw: raw };
  }

  function updateMirnaHint() {
    var m = readMirna(), el = $("mirnahint");
    if (m.kind === "name") {
      el.textContent = m.seq + "  (" + m.seq.length + " nt)";
    } else if (m.kind === "seq") {
      el.textContent = m.seq.length < 22
        ? m.seq.length + " nt sequence. Short for a mature miRNA; check it is the full strand."
        : m.seq + "  (" + m.seq.length + " nt, pasted)";
    } else if (m.kind === "bad") {
      el.textContent = "Not a miRBase name in this build, and not a sequence of at least 15 nt.";
    } else if (m.kind === "loading") {
      el.textContent = "Loading the miRBase table\u2026";
    } else {
      el.textContent = "A miRBase name, or paste a mature sequence.";
    }
  }

  /* -------------------------------------------------------------- suggest UI */

  function wireSuggest(inputId, boxId, source, onPick) {
    var input = $(inputId), box = $(boxId), items = [], sel = -1;

    function close() { box.hidden = true; items = []; sel = -1; }

    function open() {
      var q = input.value.trim().toUpperCase();
      if (q.length < 2) return close();
      var out = [], starts = [], contains = [];
      for (var i = 0; i < source.length && starts.length < 40; i++) {
        var u = source[i].toUpperCase();
        if (u.indexOf(q) === 0) starts.push(source[i]);
        else if (contains.length < 40 && u.indexOf(q) > 0) contains.push(source[i]);
      }
      out = starts.concat(contains).slice(0, 12);
      if (!out.length || (out.length === 1 && out[0].toUpperCase() === q)) return close();
      items = out;
      box.innerHTML = "";
      out.forEach(function (name, k) {
        var d = document.createElement("div");
        d.textContent = name;
        d.setAttribute("role", "option");
        if (k === sel) d.setAttribute("aria-selected", "true");
        d.addEventListener("mousedown", function (ev) {
          ev.preventDefault();
          input.value = name; close(); if (onPick) onPick();
        });
        box.appendChild(d);
      });
      box.hidden = false;
    }

    input.addEventListener("input", function () { sel = -1; open(); if (onPick) onPick(); });
    input.addEventListener("focus", open);
    input.addEventListener("blur", function () { setTimeout(close, 120); });
    input.addEventListener("keydown", function (e) {
      if (box.hidden) { if (e.key === "Enter") run(defaultMode); return; }
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        sel = (sel + (e.key === "ArrowDown" ? 1 : items.length - 1) + items.length) % items.length;
        Array.prototype.forEach.call(box.children, function (c, k) {
          if (k === sel) { c.setAttribute("aria-selected", "true"); c.scrollIntoView({ block: "nearest" }); }
          else c.removeAttribute("aria-selected");
        });
      } else if (e.key === "Enter") {
        e.preventDefault();
        if (sel >= 0) { input.value = items[sel]; close(); if (onPick) onPick(); }
        else { close(); run(defaultMode); }
      } else if (e.key === "Escape") { close(); }
    });
  }

  /* ----------------------------------------------------------------- status */

  function status(text, isErr) {
    var el = $("status");
    el.textContent = text;
    el.className = isErr ? "err" : "";
  }
  function bar(frac) { $("barfill").style.width = (Math.max(0, Math.min(1, frac)) * 100) + "%"; }

  /* ---------------------------------------------------------------- scanning */

  function run(mode) {
    if (!ready || busy) return;
    var info = modeInfo(mode) || modeInfo(defaultMode);
    if (!info) return;
    var m = readMirna();
    if (m.kind === "loading") { status("Still loading the miRBase table\u2026"); return; }
    if (m.kind === "empty" || m.kind === "bad") {
      status("Enter a miRBase name or a mature miRNA sequence.", true);
      $("mirna").focus();
      return;
    }
    var gene = $("gene").value.trim();
    if (!gene) { status("Enter a gene.", true); $("gene").focus(); return; }
    setBusy(true);
    // The transcript sequences are fetched on the first transcript scan rather than at
    // startup, so say what the wait is for instead of showing a stalled "Scoring".
    status(info.loaded ? "Scoring windows\u2026"
                       : "Fetching the " + info.space + " sequences (" + mb(info.bytes) +
                         ", once per visit)\u2026");
    bar(0);
    worker.postMessage({
      type: "scan", mode: info.id,
      mirnaName: m.name, mirnaSeq: m.seq, geneQuery: gene,
      stride: parseInt($("stride").value, 10),
      threshold: parseFloat($("threshold").value),
    });
  }

  /** A byte count as MB to one decimal; the raw blob, before any host gzip. */
  function mb(bytes) { return Math.round(bytes / 1e5) / 10 + " MB"; }

  /* ------------------------------------------------------------- rendering */

  function fmt(x, n) { return x.toFixed(n === undefined ? 3 : n); }

  /** Canonical seed classes keep the emphasised pill; seedless/centered/3' do not. */
  function canonical(label) { return /(^|\.)\d?mer|offset6mer/.test(String(label)); }

  /* Plain readings of the binding-type labels, for the pill's hover text.
   *
   * The labels themselves are not renamed. 8mer, 7mer-A1, offset 6mer, centered and
   * 3' compensatory are the field's vocabulary and this repo's own column values, so a
   * reader who learns a friendlier word here could not search for it, match it to a
   * TargetScan output, or join it to results/. The gloss explains the term instead of
   * replacing it, and the copied table still carries the raw token.
   *
   * duplex.js builds a label as a base type plus optional .GU / .3prime / .bulge
   * suffixes, so this parses rather than looks up: 7mer.GU.bulge is a reachable label.
   * No gloss may contain a double quote -- esc() escapes & < > only, and these go into a
   * title attribute.
   */
  var BASE_GLOSS = {
    "9mer": "all nine of miRNA positions 1\u20139 pair with the target",
    "8mer": "eight consecutive base pairs, starting in the seed (miRNA positions 2\u20138)",
    "8mer1A": "eight consecutive base pairs from the seed, with an A opposite miRNA " +
              "position 1",
    "7mer": "seven consecutive base pairs, starting in the seed",
    "7mer1A": "six consecutive base pairs from the seed, with an A opposite miRNA " +
              "position 1",
    "6mer": "six consecutive base pairs in the seed",
    "5mer": "five consecutive base pairs in the seed, the shortest helix this page calls " +
            "a seed match",
    "offset6mer": "six consecutive base pairs, shifted to start at miRNA position 3",
    "centered": "no seed helix: eight or more consecutive pairs across the middle of the " +
                "miRNA, positions 5\u201316",
    "3prime": "no seed helix: pairing begins at miRNA position 13 or later, towards the " +
              "3\u2032 end",
    "3prime.compensatory": "a weak seed compensated by six or more Watson\u2013Crick pairs " +
                           "in the 3\u2032 half of the miRNA",
    "seedless": "no seed helix, and no other recognised pairing pattern",
  };

  var SUFFIX_GLOSS = {
    "GU": "a G\u00b7U wobble inside the seed",
    "3prime": "three or more Watson\u2013Crick pairs in the 3\u2032 half as well",
    "bulge": "a bulged, unpaired base inside the seed helix",
  };

  function duplexGloss(label) {
    var parts = String(label).split(".");
    var base = parts.shift();
    // The only base type carrying a dot; everything after it is a suffix.
    if (base === "3prime" && parts[0] === "compensatory") {
      base = "3prime.compensatory";
      parts.shift();
    }
    var text = BASE_GLOSS[base] ||
      (/^\d+mer$/.test(base)
        ? base.replace("mer", "") + " consecutive base pairs, starting in the seed"
        : base);
    var extra = parts.map(function (s) { return SUFFIX_GLOSS[s] || s; });
    return text + (extra.length ? ". Plus " + extra.join(", ") : "") + ".";
  }

  /** "3′UTR" or "mRNA", with a typographic prime; the worker sends the plain ASCII form. */
  function spaceLabel(r) {
    return (r && r.space === "mRNA") ? "mRNA" : "3\u2032UTR";
  }

  function renderSummary(r) {
    $("resulthead").textContent = r.mirna.name + " \u00d7 " + r.gene.symbol;
    var above = 0;
    for (var i = 0; i < r.probs.length; i++) if (r.probs[i] >= r.threshold) above++;
    var html = "";
    html += '<div class="tiles">';
    html += tile("Best window", fmt(r.max));
    html += tile("Median window", fmt(r.median));
    html += tile("Peaks reported", String(r.hits.length));
    html += tile("Windows scored", String(r.probs.length));
    html += tile(spaceLabel(r) + " length", r.gene.length + " nt");
    html += "</div>";
    html += '<p class="note" style="margin-top:12px">' +
      r.gene.symbol + " \u00b7 " + r.gene.ensg + " \u00b7 " + r.gene.enst +
      " (MANE Select) \u00b7 " + r.gene.chrom + r.gene.strand +
      " \u00b7 miRNA " + r.mirna.seq +
      " \u00b7 " + above + " of " + r.probs.length + " windows at or above " +
      fmt(r.threshold, 2) + " \u00b7 scored in " + Math.round(r.ms) + " ms";
    // Where the regions are, in the same coordinates the table's Start column uses, so a
    // row can be placed without counting pixels off the track. Empty regions are left out
    // rather than printed as "0-0": 351 MANE transcripts have no annotated 5'UTR.
    var bands = regionBands(r);
    if (bands.length) {
      html += " \u00b7 " + bands.map(function (b) {
        return b.name + " " + b.lo + "\u2013" + b.hi;
      }).join(", ");
    }
    html += "</p>";
    $("summary").innerHTML = html;
  }

  function tile(k, v) {
    return '<div class="tile"><div class="k">' + k + '</div><div class="v">' + v + "</div></div>";
  }

  function css(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function drawTrack(r) {
    var cv = $("track");
    var dpr = window.devicePixelRatio || 1;
    var w = cv.clientWidth, h = 150;
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
    var g = cv.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);

    var padL = 34, padR = 8, padT = 10, padB = 20;
    var iw = w - padL - padR, ih = h - padT - padB;
    var utr = r.gene.length;
    var x = function (pos) { return padL + (utr <= 1 ? 0 : (pos / utr) * iw); };
    var y = function (p) { return padT + (1 - p) * ih; };

    g.font = '10px ' + css("--mono");
    g.textBaseline = "middle";

    // Region bands, for a whole-mRNA scan only. Drawn under the grid and the curve: they
    // are the backdrop a peak is read against, and a peak 40 nt past the stop codon reads
    // very differently from one in the middle of the CDS.
    var bands = regionBands(r);
    bands.forEach(function (b) {
      var x0 = x(b.lo), x1 = x(b.hi);
      if (b.name === "CDS") {
        g.fillStyle = css("--track");
        g.fillRect(x0, padT, Math.max(1, x1 - x0), ih);
      }
      if (x1 - x0 > 26) {                       // skip a label that would not fit
        g.fillStyle = css("--muted");
        g.textAlign = "center";
        g.fillText(b.name, (x0 + x1) / 2, padT + 6);
      }
    });

    // grid and y labels
    g.strokeStyle = css("--line"); g.fillStyle = css("--muted"); g.lineWidth = 1;
    [0, 0.25, 0.5, 0.75, 1].forEach(function (p) {
      var yy = Math.round(y(p)) + 0.5;
      g.beginPath(); g.moveTo(padL, yy); g.lineTo(w - padR, yy); g.stroke();
      g.textAlign = "right";
      g.fillText(p.toFixed(2), padL - 6, y(p));
    });

    // area under the score curve
    g.beginPath();
    g.moveTo(x(r.starts[0] + 25), y(0));
    for (var i = 0; i < r.starts.length; i++) g.lineTo(x(r.starts[i] + 25), y(r.probs[i]));
    g.lineTo(x(r.starts[r.starts.length - 1] + 25), y(0));
    g.closePath();
    g.fillStyle = css("--accent-soft");
    g.fill();

    g.beginPath();
    for (var j = 0; j < r.starts.length; j++) {
      var px = x(r.starts[j] + 25), py = y(r.probs[j]);
      if (j === 0) g.moveTo(px, py); else g.lineTo(px, py);
    }
    g.strokeStyle = css("--accent"); g.lineWidth = 1.5; g.stroke();

    // threshold
    var ty = Math.round(y(r.threshold)) + 0.5;
    g.setLineDash([4, 3]); g.strokeStyle = css("--signal"); g.lineWidth = 1;
    g.beginPath(); g.moveTo(padL, ty); g.lineTo(w - padR, ty); g.stroke();
    g.setLineDash([]);

    // reported peaks
    g.fillStyle = css("--signal");
    r.hits.forEach(function (hit) {
      var px = x(hit.start + 25), py = y(hit.prob);
      g.beginPath(); g.arc(px, py, 3, 0, Math.PI * 2); g.fill();
    });

    // Region boundaries, over the curve so they are not buried by the filled area.
    if (bands.length > 1) {
      g.setLineDash([2, 2]);
      g.strokeStyle = css("--muted");
      g.lineWidth = 1;
      bands.slice(1).forEach(function (b) {
        var bx = Math.round(x(b.lo)) + 0.5;
        g.beginPath(); g.moveTo(bx, padT); g.lineTo(bx, padT + ih); g.stroke();
      });
      g.setLineDash([]);
    }

    // x labels
    g.fillStyle = css("--muted"); g.textAlign = "left";
    g.fillText("0", padL, h - padB / 2);
    g.textAlign = "right";
    g.fillText(utr + " nt", w - padR, h - padB / 2);
    g.textAlign = "center";
    g.fillText("position in " + (r.space === "mRNA" ? "mRNA" : "3\u2032UTR"),
               padL + iw / 2, h - padB / 2);
  }

  /** The regions of the scanned sequence as [lo, hi) spans, 5'->3'. Empty for a 3'UTR. */
  function regionBands(r) {
    if (!r.hasRegions || r.gene.cdsStart === null || r.gene.cdsStart === undefined) {
      return [];
    }
    return [
      { name: "5\u2032UTR", lo: 0, hi: r.gene.cdsStart },
      { name: "CDS", lo: r.gene.cdsStart, hi: r.gene.cdsEnd },
      { name: "3\u2032UTR", lo: r.gene.cdsEnd, hi: r.gene.length },
    ].filter(function (b) { return b.hi > b.lo; });
  }

  /* One cell naming the region(s) a window falls in.
   *
   * A window that straddles a boundary gets both names and a "spans" marker rather than
   * being assigned to whichever region holds its midpoint, which would file real CDS
   * sequence under 3'UTR. 5'UTR carries a warning: the repo's evaluation stratifies by
   * region_3UTR and region_CDS only, so a 5'UTR score has never been measured against
   * anything and must not be read as if it had.
   */
  function regionCell(hit, hasRegions) {
    if (!hasRegions) return "";
    var label = hit.region || "";
    var tip = hit.spans
      ? "This 50-nt window crosses a region boundary: " +
        hit.parts.map(function (p) { return p[1] + " nt " + p[0]; }).join(", ")
      : label;
    var klass = label.indexOf("5'UTR") >= 0 ? "region warn" : "region";
    if (label.indexOf("5'UTR") >= 0) {
      tip += ". 5'UTR windows are not covered by any evaluation stratum, so this score is " +
             "uncharacterised.";
    }
    return '<td><span class="' + klass + '" title="' + esc(tip) + '">' + esc(label) +
           (hit.spans ? " \u2020" : "") + "</span></td>";
  }

  /* ------------------------------------------------------------------ sorting
   *
   * The table sorts; it never filters. A filter would make two screenshots of the same
   * scan disagree about how many peaks there are, whereas a reorder hides nothing.
   *
   * `rank` is assigned once, when the result arrives, and is the rank by score. It is not
   * the row's position, so a row keeps its identity under every sort and the # column is
   * the way back to the scored order.
   */
  var sortKey = "score", sortDesc = true;

  // Region sorts 5' to 3' along the transcript rather than alphabetically: the order a
  // reader expects from a sequence is positional, and "3'UTR" < "5'UTR" < "CDS" is not it.
  var REGION_RANK = { "5\u2032UTR": 0, "5'UTR": 0, "CDS": 1, "3\u2032UTR": 2, "3'UTR": 2 };
  function regionKey(hit) {
    var first = (hit.parts && hit.parts.length) ? hit.parts[0][0] : hit.region;
    var k = REGION_RANK[first];
    return k === undefined ? 9 : k;
  }

  var SORTERS = {
    rank: function (h) { return h.rank; },
    start: function (h) { return h.start; },
    score: function (h) { return h.prob; },
    bp: function (h) { return h.nWC + h.nGU; },
    region: regionKey,
    // Canonical seed classes first, then alphabetically inside each group: the useful
    // grouping is "has a seed helix or not", which is also what colours the pill.
    pairing: function (h) { return (canonical(h.duplex) ? "0" : "1") + h.duplex; },
  };

  /** The hits in display order. A copy: the result's own array stays as scored. */
  function sortedHits(r) {
    var key = SORTERS[sortKey] ? sortKey : "score";
    var f = SORTERS[key];
    return r.hits.slice().sort(function (a, b) {
      var x = f(a), y = f(b);
      if (x === y) return a.rank - b.rank;     // ties always in scored order
      // The tie-break is deliberately outside the negation below: reversing it too would
      // make two windows of equal score swap places just because the arrow flipped.
      return (x < y ? -1 : 1) * (sortDesc ? -1 : 1);
    });
  }

  function markSortedHeader() {
    var ths = $("hits").querySelectorAll("th[data-sort]");
    Array.prototype.forEach.call(ths, function (th) {
      if (th.getAttribute("data-sort") === sortKey) {
        th.setAttribute("aria-sort", sortDesc ? "descending" : "ascending");
      } else {
        th.removeAttribute("aria-sort");
      }
    });
  }

  function onSortClick(th) {
    var key = th.getAttribute("data-sort");
    if (!SORTERS[key]) return;
    if (key === sortKey) {
      sortDesc = !sortDesc;
    } else {
      sortKey = key;
      // First click on a column opens it the way that column is usually read: highest
      // score and most base pairs first, but earliest position and best rank first.
      sortDesc = (key === "score" || key === "bp");
    }
    if (lastResult) renderHits(lastResult);
  }

  function renderHits(r) {
    var tb = $("hits").querySelector("tbody");
    tb.innerHTML = "";
    // If a transcript scan left the table sorted by Region and the next scan is a 3'UTR,
    // the active column is not on screen; fall back rather than sort by a hidden key.
    if (sortKey === "region" && !r.hasRegions) { sortKey = "score"; sortDesc = true; }
    markSortedHeader();
    sortedHits(r).forEach(function (hit) {
      var tr = document.createElement("tr");

      // Shown as RNA. The blob is 2-bit packed genomic sequence, so a window arrives as
      // ACGT, but the column is the mRNA sense and the miRNA beside it is written in U;
      // one strand of the duplex spelled in DNA and the other in RNA reads as an error.
      // Display only: hit.seq stays as scored, and the model's encoder maps T and U to
      // the same index anyway, so nothing downstream sees a different sequence.
      var disp = rna(hit.seq);

      // Colour each target base by how it pairs in the decoded duplex, rather than
      // underlining one seed span: the duplex can be discontiguous (bulges) and can
      // reach the 3' supplementary region, neither of which a span can show.
      var seqHtml = "", cls = { 1: "", 2: " class=\"gu\"", 3: " class=\"mm\"" };
      for (var b = 0; b < disp.length; b++) {
        var mk = hit.marks[b];
        seqHtml += mk ? "<mark" + cls[mk] + ">" + esc(disp[b]) + "</mark>"
                      : esc(disp[b]);
      }

      var bp = hit.nWC + hit.nGU;
      var detail = hit.nGU ? hit.nWC + " WC + " + hit.nGU + " G\u00b7U" : String(hit.nWC);
      if (hit.nBulge) detail += ", " + hit.nBulge + " bulged";

      tr.innerHTML =
        '<td class="num">' + hit.rank + "</td>" +
        '<td class="num">' + hit.start + "\u2013" + (hit.start + 50) + "</td>" +
        regionCell(hit, r.hasRegions) +
        '<td class="num">' + fmt(hit.prob) + "</td>" +
        "<td>" + '<span class="pill ' + (canonical(hit.duplex) ? "site" : "none") +
          '" title="' + esc(duplexGloss(hit.duplex)) + '">' +
          esc(hit.duplex) + "</span></td>" +
        '<td class="num" title="' + esc(detail) + '">' + bp + "</td>" +
        '<td class="seqcell">' + seqHtml + "</td>";
      tb.appendChild(tr);
    });

    // The only line left: an empty table looks like a failure otherwise, and the cut that
    // emptied it is the one control that fixes it. Everything else the table itself says.
    $("hitsnote").hidden = r.hits.length > 0;
    $("hitsnote").textContent = r.hits.length ? "" :
      "No window reached " + fmt(r.threshold, 2) + ". Lower the cut to see the ranking anyway.";
  }

  function esc(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  /** A genomic window spelled as RNA. T only: N stays N, and nothing else can occur. */
  function rna(seq) { return String(seq).replace(/T/g, "U"); }

  /* ---------------------------------------------------------------- wiring */

  worker.onmessage = function (e) {
    var m = e.data;

    if (m.type === "progress") {
      // done/total count windows while scoring and megabytes while a blob downloads; the
      // worker names the unit when there is one, and sends no total when the host's
      // content-length cannot be trusted (a gzipped body decodes past it).
      status(m.stage + (m.total ? " " + m.done + " / " + m.total +
                                  (m.unit ? " " + m.unit : "") : "\u2026"));
      if (m.total) bar(m.done / m.total);

    } else if (m.type === "ready") {
      ready = true;
      mirnaNames = m.mirnaNames;
      symbols = m.symbols.slice().sort();
      modes = m.modes;
      defaultMode = m.defaultMode;

      // One button per published database, and nothing for a database that is not there:
      // a control that can only report "not published" is worse than no control.
      Object.keys(BUTTON).forEach(function (id) {
        $(BUTTON[id]).hidden = !modeInfo(id);
      });
      $("dbline").innerHTML = modes.map(function (d) {
        return d.nGenes.toLocaleString() + " " +
          (d.space === "mRNA" ? "spliced mRNAs" : "3\u2032UTRs");
      }).join(" \u00b7 ") +
        " (" + esc(modes[0].transcriptSet) + ", hg38/" +
        esc(String(modes[0].annotation).replace(/\.gtf\.gz$/, "")) + ") \u00b7 " +
        m.nMirnas.toLocaleString() + " mature miRNAs \u00b7 model runs in this browser";
      // Two builds from different annotations would put the same gene at two different
      // lengths, and nothing downstream would notice. Say so rather than average over it.
      if (modes.length > 1 && modes.some(function (d) {
        return d.annotation !== modes[0].annotation ||
               d.transcriptSet !== modes[0].transcriptSet;
      })) {
        $("dbline").innerHTML += ' <strong>\u2014 the two databases were built from ' +
          'different annotations; coordinates are not comparable between them.</strong>';
      }

      setBusy(false);
      status("Ready.");
      bar(0);
      mirnaLoaded.then(function () {
        wireSuggest("mirna", "mirsuggest", mirnaNames, updateMirnaHint);
        wireSuggest("gene", "genesuggest", symbols, null);
        updateMirnaHint();
        run(defaultMode);                      // open in a working state, not an empty shell
      });

    } else if (m.type === "result") {
      // The button is re-enabled in `finally`, never as the last statement of the
      // branch: a render that throws half way -- a worker whose result predates the
      // fields drawn here, say -- would otherwise leave the page's only control
      // disabled for good, with no clue why.
      try {
        lastResult = m;
        // Rank by score, fixed now: the worker sends hits already sorted by probability,
        // and every later sort is a view over this list, never a renumbering of it.
        m.hits.forEach(function (h, i) { h.rank = i + 1; });
        var mi = modeInfo(m.mode);
        if (mi) mi.loaded = true;              // its sequences are in memory from now on
        // Per result, not per page: with both buttons present the column is there for one
        // scan and gone for the next, so it follows the result being shown.
        $("regionhead").hidden = !m.hasRegions;
        $("trackhead").textContent = "Score along the " +
          (m.space === "mRNA" ? "transcript" : "3\u2032UTR");
        renderSummary(m);
        $("trackpanel").hidden = false;
        $("hitspanel").hidden = false;
        drawTrack(m);
        renderHits(m);
        status("Scored " + m.probs.length + " windows in " + Math.round(m.ms) + " ms.");
        bar(1);
      } catch (err) {
        status("Scored the windows, but could not draw them: " +
               (err && err.message ? err.message : String(err)) +
               ". Reload with a cleared cache; the page and the scanner may be " +
               "from different builds.", true);
        bar(0);
        throw err;                             // still surfaces in the console
      } finally {
        setBusy(false);
      }

    } else if (m.type === "error") {
      status(m.message, true);
      bar(0);
      setBusy(false);
    }
  };

  worker.onerror = function (e) {
    status("The scanner failed to start: " + (e.message || "unknown error"), true);
    // Leave the buttons usable once the worker has loaded: a failure during a scan is
    // worth retrying, and a dead control tells the user nothing.
    setBusy(false);
  };

  $("run").addEventListener("click", function () { run("utr3"); });
  $("runtx").addEventListener("click", function () { run("tx"); });

  // One delegated listener on the header row, so the cells stay plain <th> elements and
  // nothing has to be re-wired when the Region column appears or disappears. Keyboard:
  // the cells are focusable, and Enter and Space act like a click, as a button would.
  $("hits").querySelector("thead").addEventListener("click", function (e) {
    var th = e.target.closest ? e.target.closest("th[data-sort]") : null;
    if (th) onSortClick(th);
  });
  $("hits").querySelector("thead").addEventListener("keydown", function (e) {
    if (e.key !== "Enter" && e.key !== " ") return;
    var th = e.target.closest ? e.target.closest("th[data-sort]") : null;
    if (!th) return;
    e.preventDefault();                        // Space would scroll the page
    onSortClick(th);
  });

  $("stride").addEventListener("input", function () {
    $("strideval").textContent = $("stride").value + " nt";
  });
  $("threshold").addEventListener("input", function () {
    $("thresholdval").textContent = parseFloat($("threshold").value).toFixed(2);
  });
  $("mirna").addEventListener("input", function () { if (mirnaSet) updateMirnaHint(); });

  $("copy").addEventListener("click", function () {
    if (!lastResult) return;
    // Coordinates are offsets into whatever was scanned, so the column names and the
    // header say which: utr_start in a 3'UTR scan is not tx_start in a transcript scan.
    var whole = lastResult.space === "mRNA";
    var pre = whole ? "tx" : "utr";
    var lines = ["# MRESeeker scan: " + lastResult.mirna.name + " x " + lastResult.gene.symbol,
      "# " + lastResult.gene.enst + " (MANE Select), " +
      (whole ? "spliced mRNA " : "3'UTR ") + lastResult.gene.length + " nt",
      "# miRNA " + lastResult.mirna.seq + ", stride " + lastResult.stride +
      " nt, cut " + lastResult.threshold.toFixed(2),
      "# score ranks windows; it is not a probability that the site is functional",
      "# pairing is decoded from the sequence pair (duplex_decode.py, lambda=0), not from",
      "# the model's attribution; pair_lo/pair_hi are 0-based offsets within the window",
      "# window_seq is the mRNA sense written as RNA, as the table shows it: T -> U, and",
      "# nothing else changed from the genomic sequence that was scored"];
    if (whole) {
      lines.push("# coordinates are 0-based offsets into the spliced mRNA; CDS " +
                 lastResult.gene.cdsStart + "-" + lastResult.gene.cdsEnd +
                 ", stop codon on the 3'UTR side of the second boundary",
                 "# 5'UTR windows are covered by no evaluation stratum");
    }
    lines.push(["rank", pre + "_start", pre + "_end", "score"]
      .concat(whole ? ["region"] : [])
      .concat(["pairing", "wc", "gu", "mm", "bulged",
               "seed_paired", "pair_lo", "pair_hi", "window_seq"]).join("\t"));
    // In the table's current order, so a copied table matches what is on screen; `rank`
    // is the rank by score either way, which is what joins it back to the scan.
    sortedHits(lastResult).forEach(function (h) {
      lines.push([h.rank, h.start, h.start + 50, h.prob.toFixed(4)]
        .concat(whole ? [h.region + (h.spans ? "(spans)" : "")] : [])
        .concat([h.duplex, h.nWC, h.nGU, h.nMM, h.nBulge, h.seedPaired,
                 h.pairLo, h.pairHi, rna(h.seq)]).join("\t"));
    });
    var text = lines.join("\n");
    navigator.clipboard.writeText(text).then(function () {
      status("Copied " + lastResult.hits.length + " rows to the clipboard.");
    }, function () {
      status("The browser refused clipboard access; select the table and copy it.", true);
    });
  });

  // The worker sends mirnaNames with ready; build the name -> sequence map from the
  // same JSON so the hint shows the exact sequence that will be scored.
  mirnaLoaded = fetch("data/mirnas.json").then(function (r) { return r.json(); })
    .then(function (d) {
      mirnaSet = new Map();
      Object.keys(d.mirna).forEach(function (k) { mirnaSet.set(k, d.mirna[k][0]); });
      updateMirnaHint();
    })
    .catch(function () { mirnaSet = new Map(); });

  addEventListener("resize", function () { if (lastResult) drawTrack(lastResult); });

  status("Loading the model and sequence database\u2026");
  worker.postMessage({ type: "load" });
})();
