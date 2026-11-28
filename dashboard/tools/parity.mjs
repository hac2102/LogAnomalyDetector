import fs from "fs";
const [site, sp] = process.argv.slice(2);
const { LogAnomalyDetector } = await import(`file://${site}/public/js/detector.js`);
const model = JSON.parse(fs.readFileSync(`${site}/public/data/model.json`));
const ex = JSON.parse(fs.readFileSync(`${site}/public/data/examples.json`));
const ref = JSON.parse(fs.readFileSync(`${sp}/reference.json`));
const det = new LogAnomalyDetector(model);
let bad = 0;
const fields = ["block_id", "n_events", "anomaly", "lstm_flag", "isolation_flag", "isolation_score", "cluster", "seen_before_distance", "surprising_event"];
for (const e of ex) {
  const js = det.predict(e.text.split("\n").filter((l) => l.trim()));
  const py = ref[e.id];
  if (js.length !== py.length) { console.log("BLOCK COUNT DIFF", e.id); bad++; continue; }
  js.forEach((r, i) => fields.forEach((f) => {
    const a = r[f], b = py[i][f];
    const ok = typeof a === "number" && typeof b === "number" ? Math.abs(a - b) < 1e-3 : a === b;
    if (!ok) { bad++; console.log("DIFF", e.id, f, a, b); }
  }));
  console.log(e.id, js.map((r) => `${r.block_id.slice(-6)} ${r.anomaly ? "ANOMALY" : "normal"} iso=${r.isolation_score} cl=${r.cluster}`).join(" | "));
}
const iso = ref._iso_random; let maxd = 0;
iso.X.forEach((x, i) => { maxd = Math.max(maxd, Math.abs(det.isoScore(x) - iso.score[i])); });
console.log("Isolation Forest, 200 random vectors: max |JS - sklearn| =", maxd.toExponential(2));
const L = ref._lstm_logits; let maxl = 0, sameTop = 0;
L.x.forEach((ctx, i) => {
  const z = det.logits(ctx); z.forEach((v, j) => { maxl = Math.max(maxl, Math.abs(v - L.y[i][j])); });
  const t1 = z.map((v, j) => [v, j]).sort((a, b) => b[0] - a[0]).slice(0, 9).map((p) => p[1]).join();
  const t2 = L.y[i].map((v, j) => [v, j]).sort((a, b) => b[0] - a[0]).slice(0, 9).map((p) => p[1]).join();
  if (t1 === t2) sameTop++;
});
console.log("LSTM logits: max |JS - PyTorch| =", maxl.toExponential(2), "| identical top-9:", sameTop, "/", L.x.length);
if (maxd > 1e-6 || maxl > 1e-4) bad++;
console.log(bad ? `FAILED (${bad})` : "ALL MATCH");
