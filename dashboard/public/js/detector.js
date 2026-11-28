// In-browser port of src/inference.py (LogAnomalyDetector).
// Same masking, template matching, Isolation Forest scoring, DeepLog-style LSTM
// and incident clustering as the Python notebook, using the exported trained weights.

const LINE_RE = /^\d{6}\s+\d{6}\s+\d+\s+\w+\s+[\w.$]+:\s+(.*)$/;
const BLK_RE = /blk_-?\d+/g;
const BLK_RUN_RE = /<BLK>(?:\s+<BLK>)+/g;
const IP_RE = /(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?/g;
const NUM_RE = /\b\d+\b/g;

export function mask(content) {
  let s = content.replace(BLK_RE, "<BLK>");
  s = s.replace(BLK_RUN_RE, "<BLK>");
  s = s.replace(IP_RE, "<IP>");
  return s.replace(NUM_RE, "<NUM>");
}

const escapeRe = (s) => s.replace(/[.*+?^${}()|[\]\\/\-]/g, "\\$&");

function templateRegex(t) {
  const parts = t.split("<*>");
  return { rx: new RegExp("^" + parts.map(escapeRe).join(".*") + "$"),
           specificity: parts.reduce((a, p) => a + p.length, 0) };
}

// Python's average path length c(n) used by Isolation Forest
function avgPath(n) {
  if (n <= 1) return 0;
  if (n === 2) return 1;
  return 2 * (Math.log(n - 1) + 0.5772156649015329) - (2 * (n - 1)) / n;
}

const sigmoid = (x) => 1 / (1 + Math.exp(-x));

export class LogAnomalyDetector {
  constructor(model) {
    this.m = model;
    this.templates = Object.fromEntries(Object.entries(model.templates).map(([k, v]) => [Number(k), v]));
    this.nEvents = model.n_events;
    // most specific template first (stable sort, like Python's sorted)
    this.rx = Object.entries(this.templates)
      .map(([e, t]) => ({ e: Number(e), ...templateRegex(t) }))
      .sort((a, b) => b.specificity - a.specificity);
    this.cache = new Map();
    this.windowCache = new Map();
    const L = model.lstm;
    this.g = L.g; this.H = L.H;
    this.emb = L["emb.weight"];
    this.layers = [0, 1].map((l) => ({
      wih: L[`lstm.weight_ih_l${l}`], whh: L[`lstm.weight_hh_l${l}`],
      bih: L[`lstm.bias_ih_l${l}`], bhh: L[`lstm.bias_hh_l${l}`],
    }));
    this.fcW = L["fc.weight"]; this.fcB = L["fc.bias"];
    this.isoNorm = model.iso.trees.length * avgPath(model.iso.max_samples);
  }

  eventId(masked) {
    const norm = masked.trim().split(/\s+/).join(" ");
    if (!this.cache.has(norm)) {
      const hit = this.rx.find((r) => r.rx.test(norm));
      this.cache.set(norm, hit ? hit.e : 0);          // 0 = matches no known template
    }
    return this.cache.get(norm);
  }

  parse(lines) {
    const seqs = new Map(), unseen = new Map();
    for (const line of lines) {
      const m = LINE_RE.exec(line.trim());
      if (!m) continue;
      const content = m[1];
      const blocks = [...new Set(content.match(BLK_RE) || [])];
      if (!blocks.length) continue;
      const eid = this.eventId(mask(content));
      for (const b of blocks) {
        if (!seqs.has(b)) seqs.set(b, []);
        if (eid === 0) {
          if (!unseen.has(b)) unseen.set(b, []);
          unseen.get(b).push(content.slice(0, 100));
        } else seqs.get(b).push(eid);
      }
    }
    return { seqs, unseen };
  }

  // Isolation Forest anomaly score (= -score_samples in scikit-learn); higher = more anomalous
  isoScore(counts) {
    let total = 0;
    for (const t of this.m.iso.trees) {
      let node = 0, depth = 0;
      while (t.l[node] !== -1) {
        node = Math.fround(counts[t.f[node]]) <= t.t[node] ? t.l[node] : t.r[node];
        depth += 1;
      }
      total += depth + avgPath(t.n[node]);
    }
    return Math.pow(2, -total / this.isoNorm);
  }

  // DeepLog forward pass: 10 previous event ids -> scores for the next event
  logits(context) {
    let xs = context.map((e) => this.emb[e]);
    for (const { wih, whh, bih, bhh } of this.layers) {
      const hid = whh[0].length;
      let h = new Array(hid).fill(0), c = new Array(hid).fill(0);
      const out = [];
      for (const x of xs) {
        const gates = new Array(4 * hid);
        for (let j = 0; j < 4 * hid; j++) {
          let s = bih[j] + bhh[j];
          const wi = wih[j], wh = whh[j];
          for (let k = 0; k < x.length; k++) s += wi[k] * x[k];
          for (let k = 0; k < hid; k++) s += wh[k] * h[k];
          gates[j] = s;
        }
        const nh = new Array(hid), nc = new Array(hid);
        for (let k = 0; k < hid; k++) {
          const i = sigmoid(gates[k]), f = sigmoid(gates[hid + k]);
          const g = Math.tanh(gates[2 * hid + k]), o = sigmoid(gates[3 * hid + k]);
          nc[k] = f * c[k] + i * g;
          nh[k] = o * Math.tanh(nc[k]);
        }
        h = nh; c = nc; out.push(h);
      }
      xs = out;
    }
    const hLast = xs[xs.length - 1];
    return this.fcW.map((w, v) => w.reduce((a, wk, k) => a + wk * hLast[k], this.fcB[v]));
  }

  topk(context, k) {
    const key = context.join(",");
    if (!this.windowCache.has(key)) {
      const z = this.logits(context);
      this.windowCache.set(key, z.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, Math.max(k, 3)).map((p) => p[1]));
    }
    return this.windowCache.get(key).slice(0, k);
  }

  lstm(seq) {
    const padded = new Array(this.H).fill(0).concat(seq);
    let where = null, expected = null;
    for (let p = 0; p < seq.length; p++) {
      const ctx = padded.slice(p, p + this.H), target = padded[p + this.H];
      const top = this.topk(ctx, this.g);
      if (!top.includes(target)) { where = p; expected = this.topk(ctx, 3); break; }
    }
    return { flag: where !== null, where, expected };
  }

  predict(lines) {
    const { seqs, unseen } = this.parse(lines);
    const out = [];
    for (const [b, seq] of seqs) {
      const counts = new Array(this.nEvents).fill(0);
      for (const e of seq) counts[e - 1] += 1;
      const isoScore = this.isoScore(counts);
      const isoFlag = isoScore >= this.m.iso.threshold;
      const l = seq.length ? this.lstm(seq) : { flag: false, where: null, expected: null };
      const newPat = unseen.has(b);
      const rec = {
        block_id: b, n_events: seq.length, sequence: seq,
        anomaly: l.flag || newPat, lstm_flag: l.flag, isolation_flag: isoFlag,
        isolation_score: Math.round(isoScore * 1e4) / 1e4, threshold: this.m.iso.threshold,
        unseen_patterns: unseen.get(b) || [],
        surprising_index: l.where, surprising_event: l.where !== null ? this.templates[seq[l.where]] : null,
        expected_events: l.expected ? l.expected.filter((e) => e > 0).map((e) => this.templates[e]) : null,
        cluster: null, cluster_name: null, seen_before_distance: null,
      };
      if ((rec.anomaly || isoFlag) && !newPat) {
        const z = counts.map((v) => Math.log1p(v));
        const d2 = (a) => a.reduce((s, v, i) => s + (v - z[i]) ** 2, 0);
        const dists = this.m.km.centers.map(d2);
        const c = dists.indexOf(Math.min(...dists));
        rec.cluster = c;
        rec.cluster_name = this.m.km.names[String(c)];
        rec.seen_before_distance = Math.round(Math.sqrt(Math.min(...this.m.past.map(d2))) * 1e3) / 1e3;
      }
      out.push(rec);
    }
    return out;
  }
}
