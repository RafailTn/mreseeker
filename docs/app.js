/* app.js — UI for the MRESeeker 3'UTR scan. All inference happens in scan-worker.js. */
(function () {
  "use strict";

  var $ = function (id) { return document.getElementById(id); };
  // type: "module" -- scan-worker.js imports the onnxruntime ESM bundle.
  // The ?v= is a cache-buster: browsers hold on to worker scripts, and a stale worker
  // reports exactly the same failure as an unfixed one. Bump it when the worker changes.
  var worker = new Worker("scan-worker.js?v=3", { type: "module" });
  var mirnaNames = [], symbols = [], mirnaSet = null, ready = false, lastResult = null;
  var mirnaLoaded = null;      // resolves once data/mirnas.json is parsed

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
      if (box.hidden) { if (e.key === "Enter") $("run").click(); return; }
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
        else { close(); $("run").click(); }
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

  function run() {
    if (!ready) return;
    var m = readMirna();
    if (m.kind === "loading") { status("Still loading the miRBase table\u2026"); return; }
    if (m.kind === "empty" || m.kind === "bad") {
      status("Enter a miRBase name or a mature miRNA sequence.", true);
      $("mirna").focus();
      return;
    }
    var gene = $("gene").value.trim();
    if (!gene) { status("Enter a gene.", true); $("gene").focus(); return; }
    $("run").disabled = true;
    $("selftest").disabled = true;
    status("Scoring windows\u2026");
    bar(0);
    worker.postMessage({
      type: "scan", mirnaName: m.name, mirnaSeq: m.seq, geneQuery: gene,
      stride: parseInt($("stride").value, 10),
      threshold: parseFloat($("threshold").value),
    });
  }

  /* ------------------------------------------------------------- rendering */

  function fmt(x, n) { return x.toFixed(n === undefined ? 3 : n); }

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
    html += tile("3\u2032UTR length", r.gene.length + " nt");
    html += tile("Seed matches", String(r.nSeedSites));
    html += "</div>";
    html += '<p class="note" style="margin-top:12px">' +
      r.gene.symbol + " \u00b7 " + r.gene.ensg + " \u00b7 " + r.gene.enst +
      " (MANE Select) \u00b7 " + r.gene.chrom + r.gene.strand +
      " \u00b7 miRNA " + r.mirna.seq + " \u00b7 seed match sought: <code>" +
      r.mirna.seed + "</code>" +
      " \u00b7 " + above + " of " + r.probs.length + " windows at or above " +
      fmt(r.threshold, 2) + " \u00b7 scored in " + Math.round(r.ms) + " ms</p>";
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

    // x labels
    g.fillStyle = css("--muted"); g.textAlign = "left";
    g.fillText("0", padL, h - padB / 2);
    g.textAlign = "right";
    g.fillText(utr + " nt", w - padR, h - padB / 2);
    g.textAlign = "center";
    g.fillText("position in 3\u2032UTR", padL + iw / 2, h - padB / 2);

    $("tracknote").textContent =
      "One point per 50-nt window, plotted at the window midpoint. Dashed line is the " +
      fmt(r.threshold, 2) + " cut; filled dots are the peaks listed below.";
  }

  function renderHits(r) {
    var tb = $("hits").querySelector("tbody");
    tb.innerHTML = "";
    r.hits.forEach(function (hit, k) {
      var tr = document.createElement("tr");

      var seqHtml;
      if (hit.seedLo >= 0) {
        seqHtml = esc(hit.seq.slice(0, hit.seedLo)) + "<mark>" +
          esc(hit.seq.slice(hit.seedLo, hit.seedHi)) + "</mark>" +
          esc(hit.seq.slice(hit.seedHi));
      } else {
        seqHtml = esc(hit.seq);
      }

      tr.innerHTML =
        '<td class="num">' + (k + 1) + "</td>" +
        '<td class="num">' + hit.start + "\u2013" + (hit.start + 50) + "</td>" +
        '<td class="num">' + fmt(hit.prob) + "</td>" +
        "<td>" + (hit.seed === "none"
          ? '<span class="pill none">none</span>'
          : '<span class="pill site">' + hit.seed + "</span>") + "</td>" +
        '<td class="seqcell">' + seqHtml + "</td>";
      tb.appendChild(tr);
    });

    var noSeed = r.hits.filter(function (h) { return h.seed === "none"; }).length;
    $("hitsnote").textContent = r.hits.length
      ? "Local maxima at or above " + fmt(r.threshold, 2) +
        ", no two within 25 nt. " + noSeed + " of " + r.hits.length +
        " carry no canonical seed match; the highlight marks the matched bases."
      : "No window reached " + fmt(r.threshold, 2) + ". Lower the cut to see the ranking anyway.";

    exportRows(r);
  }

  function esc(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  /* Viewers export the page as Markdown by copying the DOM, so hand over every row. */
  function exportRows(r) {
    var rows = r.hits.map(function (hit, k) {
      return {
        "#": String(k + 1),
        "Start": hit.start + "-" + (hit.start + 50),
        "Score": fmt(hit.prob),
        "Seed match": hit.seed,
        "Window": hit.seq,
      };
    });
    window.__exportRows = rows;
  }

  addEventListener("claude:export", function (e) {
    if (window.__exportRows) e.detail.setRows("#hits", window.__exportRows);
  });

  /* -------------------------------------------------------------- self-test */

  function renderSelftest(d) {
    var html = '<div class="tablewrap"><table class="selftest"><thead><tr>' +
      "<th>Pair</th><th>Windows</th><th>Max difference</th><th></th>" +
      "</tr></thead><tbody>";
    d.rows.forEach(function (row) {
      if (row.status === "skipped") {
        html += "<tr><td>" + esc(row.pair) + '</td><td colspan="3">skipped: ' +
          esc(row.detail) + "</td></tr>";
        return;
      }
      html += "<tr><td>" + esc(row.pair) + "</td><td>" + row.n + "</td><td>" +
        row.maxDiff.toExponential(1) + '</td><td class="' +
        (row.status === "pass" ? "pass" : "fail") + '">' + row.status + "</td></tr>";
    });
    html += "</tbody></table></div>";
    html += '<p class="note" style="margin-top:10px">Largest disagreement with <code>' +
      esc(d.source) + "</code> across every window: <strong>" +
      d.worst.toExponential(1) + "</strong>. Anything under 1e-4 means the browser " +
      "reproduces the Python pipeline; float32 rounding alone lands near 1e-7.</p>";
    $("selftestout").innerHTML = html;
  }

  /* ---------------------------------------------------------------- wiring */

  worker.onmessage = function (e) {
    var m = e.data;

    if (m.type === "progress") {
      status(m.stage + (m.total ? " " + m.done + " / " + m.total : "\u2026"));
      if (m.total) bar(m.done / m.total);

    } else if (m.type === "ready") {
      ready = true;
      mirnaNames = m.mirnaNames;
      symbols = m.symbols.slice().sort();
      $("dbline").innerHTML = m.nGenes.toLocaleString() + " genes (" +
        esc(m.transcriptSet) + " 3\u2032UTRs, hg38/" + esc(m.annotation.replace(/\.gtf\.gz$/, "")) +
        ") \u00b7 " + m.nMirnas.toLocaleString() + " mature miRNAs \u00b7 model runs in this browser";
      $("run").disabled = false;
      $("selftest").disabled = !m.hasExpected;
      status("Ready.");
      bar(0);
      mirnaLoaded.then(function () {
        wireSuggest("mirna", "mirsuggest", mirnaNames, updateMirnaHint);
        wireSuggest("gene", "genesuggest", symbols, null);
        updateMirnaHint();
        run();                                 // open in a working state, not an empty shell
      });

    } else if (m.type === "result") {
      lastResult = m;
      renderSummary(m);
      $("trackpanel").hidden = false;
      $("hitspanel").hidden = false;
      drawTrack(m);
      renderHits(m);
      status("Scored " + m.probs.length + " windows in " + Math.round(m.ms) + " ms.");
      bar(1);
      $("run").disabled = false;
      $("selftest").disabled = false;

    } else if (m.type === "selftest") {
      renderSelftest(m);
      status(m.worst < 1e-4
        ? "Self-test passed: matches Python to " + m.worst.toExponential(1) + "."
        : "Self-test FAILED: worst gap " + m.worst.toExponential(1) + ".",
        !(m.worst < 1e-4));
      $("run").disabled = false;
      $("selftest").disabled = false;

    } else if (m.type === "error") {
      status(m.message, true);
      bar(0);
      $("run").disabled = !ready;
      $("selftest").disabled = !ready;
    }
  };

  worker.onerror = function (e) {
    status("The scanner failed to start: " + (e.message || "unknown error"), true);
  };

  $("run").addEventListener("click", run);
  $("selftest").addEventListener("click", function () {
    $("selftest").disabled = true;
    $("run").disabled = true;
    $("selftestout").innerHTML = "";
    status("Running the self-test\u2026");
    worker.postMessage({ type: "selftest" });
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
    var lines = ["# MRESeeker scan: " + lastResult.mirna.name + " x " + lastResult.gene.symbol,
      "# " + lastResult.gene.enst + " (MANE Select), 3'UTR " + lastResult.gene.length + " nt",
      "# miRNA " + lastResult.mirna.seq + ", stride " + lastResult.stride +
      " nt, cut " + lastResult.threshold.toFixed(2),
      "# score ranks windows; it is not a probability that the site is functional",
      ["rank", "utr_start", "utr_end", "score", "seed_match", "window_seq"].join("\t")];
    lastResult.hits.forEach(function (h, k) {
      lines.push([k + 1, h.start, h.start + 50, h.prob.toFixed(4), h.seed, h.seq].join("\t"));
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
