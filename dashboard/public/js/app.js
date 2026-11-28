import { LogAnomalyDetector } from "./detector.js";

const NAVY = "#1f3a5f", ORANGE = "#d98c3f", GREY = "#9aa5b1", GREEN = "#6f9a57", TEAL = "#3f8f8f";
const VARIANTS = [
  ["isolation_forest_default", "Isolation Forest (original)", "none"],
  ["isolation_forest_tuned", "Isolation Forest (tuned)", "none"],
  ["lstm_normal_only", "LSTM (normal blocks)", "normal blocks"],
  ["lstm_unlabeled", "LSTM (no labels)", "none"],
  ["random_forest_supervised", "Random Forest (supervised ref.)", "all"],
];
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const std = (a) => { const m = mean(a); return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / (a.length - 1)); };
const f3 = (v) => v.toFixed(3);

Chart.defaults.font.family = "Inter, system-ui, sans-serif";
Chart.defaults.font.size = 13;
Chart.defaults.color = "#5a6778";

// ------------------------------------------------------------------ results
async function renderResults() {
  const { runs } = await (await fetch("data/results.json")).json();
  const get = (split, model, seed) => runs[`${split}|${seed}|${model}`];
  const stats = {};
  for (const split of ["random", "chrono"]) for (const [m] of VARIANTS) {
    const rs = [0, 1, 2, 3, 4].map((s) => get(split, m, s)).filter(Boolean);
    stats[`${split}|${m}`] = Object.fromEntries(["precision", "recall", "f1"].map((k) => [k, { m: mean(rs.map((r) => r[k])), s: std(rs.map((r) => r[k])) }]));
    stats[`${split}|${m}`].runs = rs.map((r) => r.f1);
  }
  const wins = (split) => [0, 1, 2, 3, 4].filter((s) => get(split, "lstm_normal_only", s).f1 > get(split, "isolation_forest_tuned", s).f1).length;
  document.getElementById("winsRandom").textContent = `${wins("random")} / 5`;
  document.getElementById("winsChrono").textContent = `${wins("chrono")} / 5`;

  // grouped bar chart with error bars drawn by a tiny plugin
  const errBars = {
    id: "errBars",
    afterDatasetsDraw(chart) {
      const { ctx } = chart;
      chart.data.datasets.forEach((ds, di) => {
        chart.getDatasetMeta(di).data.forEach((bar, i) => {
          const sd = ds.sd[i], y = chart.scales.y;
          const top = y.getPixelForValue(ds.data[i] + sd), bot = y.getPixelForValue(ds.data[i] - sd);
          ctx.save(); ctx.strokeStyle = "#18222f"; ctx.lineWidth = 1.2;
          ctx.beginPath(); ctx.moveTo(bar.x, top); ctx.lineTo(bar.x, bot);
          ctx.moveTo(bar.x - 4, top); ctx.lineTo(bar.x + 4, top); ctx.moveTo(bar.x - 4, bot); ctx.lineTo(bar.x + 4, bot);
          ctx.stroke(); ctx.restore();
        });
      });
    },
  };
  const mk = (split, color, label) => ({
    label, backgroundColor: color, borderRadius: 4,
    data: VARIANTS.map(([m]) => stats[`${split}|${m}`].f1.m), sd: VARIANTS.map(([m]) => stats[`${split}|${m}`].f1.s),
  });
  new Chart(document.getElementById("chartF1"), {
    type: "bar", plugins: [errBars],
    data: { labels: VARIANTS.map(([, l]) => l.replace(" (", "\n(").split("\n")), datasets: [mk("random", "#4a6fa5", "Random split"), mk("chrono", ORANGE, "Chronological split")] },
    options: {
      maintainAspectRatio: false, scales: { y: { min: 0, max: 1.05, title: { display: true, text: "Test F1" } }, x: { ticks: { font: { size: 11 }, maxRotation: 0, autoSkip: false } } },
      plugins: { legend: { position: "top", align: "start" },
        tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${f3(c.raw)} ± ${f3(c.dataset.sd[c.dataIndex])}` } } },
    },
  });
  const lineDs = [["lstm_normal_only", NAVY, "LSTM (normal blocks)"], ["isolation_forest_tuned", ORANGE, "Isolation Forest (tuned)"],
    ["isolation_forest_default", GREY, "Isolation Forest (original)"], ["lstm_unlabeled", GREEN, "LSTM (no labels)"]]
    .map(([m, c, l]) => ({ label: l, data: stats[`chrono|${m}`].runs, borderColor: c, backgroundColor: c, tension: 0, pointRadius: 5 }));
  new Chart(document.getElementById("chartRuns"), {
    type: "line", data: { labels: ["Run 1", "Run 2", "Run 3", "Run 4", "Run 5"], datasets: lineDs },
    options: { maintainAspectRatio: false, scales: { y: { min: 0.5, max: 0.95, title: { display: true, text: "Test F1" } } },
      plugins: { legend: { position: "top", align: "start", labels: { boxWidth: 12 } } } },
  });

  // table
  const cell = (o) => `${f3(o.m)} <span class="pm">± ${f3(o.s)}</span>`;
  let html = "<thead><tr><th>Model</th><th>Precision</th><th>Recall</th><th>F1</th><th>Labels used</th></tr></thead><tbody>";
  for (const [split, title] of [["random", "Random split (stratified 70/30)"], ["chrono", "Chronological split (train on past, test on future)"]]) {
    html += `<tr class="group"><td colspan="5">${title}</td></tr>`;
    for (const [m, l, lab] of VARIANTS) {
      const s = stats[`${split}|${m}`];
      html += `<tr class="${m === "lstm_normal_only" ? "best" : ""}"><td>${l}</td><td>${cell(s.precision)}</td><td>${cell(s.recall)}</td><td>${cell(s.f1)}</td><td class="labels">${lab}</td></tr>`;
    }
  }
  document.getElementById("resultsTable").innerHTML = html + "</tbody>";
}

// ------------------------------------------------------------------ demo
// readable names for the two clusters (same clusters as models/detector_config.json)
const CLUSTER_LABELS = {
  0: "completed writes and deletes (mixed: real anomalies and false alarms)",
  1: "write exceptions (real incidents: 100% anomalous on unseen data)",
};
const shortName = (t) => t.replace(/<[^>]+>|BLOCK\*|NameSystem\.|dfs\.|java\.(io|net|nio)\./g, " ").replace(/[^\w\s]/g, " ").trim().split(/\s+/).slice(0, 3).join(" ");

function renderBlock(r, det) {
  const isoPct = Math.min(100, Math.max(0, (r.isolation_score - 0.35) / 0.45 * 100));
  const thrPct = (r.threshold - 0.35) / 0.45 * 100;
  let explain = "";
  if (r.unseen_patterns.length) {
    explain += `<div class="explain bad"><b>NEW PATTERN:</b> ${r.unseen_patterns.length} line(s) match none of the 46 learned templates.
      ${r.unseen_patterns.map((u) => `<p class="mono-s">${esc(u)}</p>`).join("")}</div>`;
  }
  if (r.lstm_flag) {
    explain += `<div class="explain bad"><b>First surprising event</b> (event ${r.surprising_index + 1} of ${r.n_events}):
      <p class="mono-s">${esc(r.surprising_event)}</p>
      ${r.expected_events && r.expected_events.length ? `<div style="margin-top:8px">The LSTM expected, most likely first:</div>${r.expected_events.map((e) => `<p class="mono-s">${esc(e)}</p>`).join("")}` : ""}</div>`;
  }
  if (r.cluster !== null) {
    const seen = r.seen_before_distance === 0 ? "an exact repeat of a past flagged pattern" : `a variant, distance ${r.seen_before_distance} from the nearest past pattern`;
    explain += `<div class="explain info"><b>Incident type:</b> cluster ${r.cluster}, ${esc(CLUSTER_LABELS[r.cluster] || r.cluster_name)}.<br><span style="color:var(--muted)">Seen before? ${seen}.</span></div>`;
  } else if (r.unseen_patterns.length) {
    explain += `<div class="explain info"><b>Incident type:</b> NEW PATTERN (no known incident cluster applies).</div>`;
  }
  if (!r.anomaly && !r.isolation_flag) explain += `<div class="explain info">Every event was among the LSTM's top-${det.g} predictions, and the count profile is typical: <b>normal</b>.</div>`;
  const tl = r.sequence.map((e, i) => {
    const cls = r.surprising_index === null ? "" : i === r.surprising_index ? "hit" : i > r.surprising_index ? "after" : "";
    return `<span class="ev ${cls}" title="E${e}: ${esc(det.templates[e])}">E${e} ${esc(shortName(det.templates[e]))}</span>`;
  }).join("");
  return `<div class="block ${r.anomaly ? "anom" : ""}">
    <div class="block-head"><span class="block-id">${esc(r.block_id)}</span><span class="verdict ${r.anomaly ? "anom" : ""}">${r.anomaly ? "ANOMALY" : "NORMAL"}</span></div>
    <div class="facts">
      <div class="fact"><span class="fact-l">Events in block</span><span class="fact-v">${r.n_events}</span></div>
      <div class="fact"><span class="fact-l">LSTM (sequence)</span><span class="fact-v ${r.lstm_flag ? "on" : "off"}">${r.lstm_flag ? "flagged" : "ok"}</span></div>
      <div class="fact"><span class="fact-l">Isolation Forest score ${r.isolation_score.toFixed(3)}</span><span class="fact-v ${r.isolation_flag ? "on" : "off"}">${r.isolation_flag ? "flagged" : "ok"}</span>
        <div class="gauge" title="score vs threshold ${r.threshold.toFixed(3)}"><div class="gauge-fill" style="width:${isoPct}%"></div><div class="gauge-thr" style="left:${thrPct}%"></div></div></div>
    </div>
    ${explain}
    ${r.n_events ? `<div class="timeline-l">Event sequence (hover for the full template)</div><div class="timeline">${tl}</div>` : ""}
  </div>`;
}

async function setupDemo() {
  const [model, examples] = await Promise.all([
    fetch("data/model.json").then((r) => r.json()),
    fetch("data/examples.json").then((r) => r.json()),
  ]);
  const det = new LogAnomalyDetector(model);
  const input = document.getElementById("logInput"), out = document.getElementById("output");
  const btn = document.getElementById("analyze"), status = document.getElementById("status");
  let currentDesc = "";
  const chips = document.getElementById("examples");
  chips.innerHTML = examples.map((e) => `<button class="chip" data-id="${e.id}">${esc(e.label)}</button>`).join("");
  chips.addEventListener("click", (ev) => {
    const b = ev.target.closest(".chip"); if (!b) return;
    const e = examples.find((x) => x.id === b.dataset.id);
    chips.querySelectorAll(".chip").forEach((c) => c.classList.toggle("active", c === b));
    input.value = e.text; currentDesc = e.desc; run();
  });
  input.addEventListener("input", () => { currentDesc = ""; chips.querySelectorAll(".chip").forEach((c) => c.classList.remove("active")); });
  document.getElementById("clear").addEventListener("click", () => {
    input.value = ""; currentDesc = ""; chips.querySelectorAll(".chip").forEach((c) => c.classList.remove("active"));
    out.innerHTML = `<div class="empty">Choose an example or paste log lines, then press <b>Analyze</b>.</div>`; status.textContent = "";
  });
  function run() {
    const lines = input.value.split("\n").filter((l) => l.trim());
    const t0 = performance.now();
    const res = det.predict(lines);
    const ms = Math.round(performance.now() - t0);
    if (!res.length) {
      out.innerHTML = `<div class="empty">No HDFS lines with a <code>blk_</code> ID found. Lines must look like
        <code>081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_…</code></div>`;
      status.textContent = ""; return;
    }
    const flagged = res.filter((r) => r.anomaly);
    const types = new Set(flagged.map((r) => (r.unseen_patterns.length ? "new" : `c${r.cluster}`)));
    out.innerHTML = (currentDesc ? `<p class="example-desc">${esc(currentDesc)}</p>` : "") +
      `<div class="summary">${res.length} block${res.length > 1 ? "s" : ""} → ${flagged.length} flagged → ${types.size} incident type${types.size === 1 ? "" : "s"}</div>` +
      res.map((r) => renderBlock(r, det)).join("");
    status.textContent = `${lines.length} lines analysed in ${ms} ms, in your browser`;
  }
  btn.addEventListener("click", run);
  btn.disabled = false; btn.textContent = "Analyze";
}

renderResults().catch((e) => console.error(e));
setupDemo().catch((e) => { console.error(e); document.getElementById("analyze").textContent = "Could not load models"; });
