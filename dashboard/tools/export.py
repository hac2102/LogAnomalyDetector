"""Export the trained models to JSON for the browser, and compute Python reference outputs."""
import json, sys, os, re
import numpy as np, joblib, torch, pandas as pd
SP, SITE = sys.argv[1], sys.argv[2]
M = f"{SP}/models"
cfg = json.load(open(f"{M}/detector_config.json"))
tpl = pd.read_csv(f"{M}/hdfs_templates_drain.csv", index_col=0)["template"]
iso = joblib.load(f"{M}/final_isoforest.joblib")
km = joblib.load(f"{M}/final_kmeans.joblib")
sd = {k: v.numpy() for k, v in torch.load(f"{M}/final_lstm.pt", map_location="cpu").items()}
r6 = lambda a: np.round(np.asarray(a, dtype=np.float64), 7).tolist()
trees = []
for est, feats in zip(iso.estimators_, iso.estimators_features_):
    t = est.tree_
    trees.append({"f": [int(feats[i]) if i >= 0 else -1 for i in t.feature], "t": r6(t.threshold),
                  "l": t.children_left.tolist(), "r": t.children_right.tolist(), "n": t.n_node_samples.tolist()})
model = {
  "templates": {int(k): v for k, v in tpl.items()}, "n_events": cfg["n_events"],
  "iso": {"trees": trees, "max_samples": int(iso.max_samples_), "threshold": cfg["isoforest"]["threshold"]},
  "lstm": {"g": cfg["lstm"]["g"], "H": 10, **{k: r6(v) for k, v in sd.items()}},
  "km": {"centers": r6(km.cluster_centers_), "names": cfg["clusters"]["names"]},
  "past": r6(np.load(f"{M}/final_past_vectors.npy")),
}
json.dump(model, open(f"{SITE}/public/data/model.json", "w"), separators=(",", ":"))
print("model.json", os.path.getsize(f"{SITE}/public/data/model.json") // 1024, "KB")

# results data for the charts
runs = json.load(open(f"{M}/eval_runs.json"))
json.dump({"runs": runs, "config": cfg, "clusters": pd.read_csv(f"{M}/cluster_table.csv").to_dict("records")},
          open(f"{SITE}/public/data/results.json", "w"), indent=1)

# Python reference outputs with the real inference module
sys.path.insert(0, f"{SP}/ref")
from src.inference import LogAnomalyDetector
det = LogAnomalyDetector(f"{SP}/ref")
ex = json.load(open(f"{SITE}/public/data/examples.json"))
ref = {}
for e in ex:
    res = det.predict([l for l in e["text"].splitlines() if l.strip()])
    ref[e["id"]] = res
    for r in res:
        print(e["id"], r["block_id"], "ANOMALY" if r["anomaly"] else "normal", "lstm", r["lstm_flag"], "iso", r["isolation_flag"],
              r["isolation_score"], "| cluster", r["cluster"], r["seen_before_distance"], "|", (r["surprising_event"] or "")[:50])
# extra parity cases: random count vectors through the forest, and raw LSTM logits
rng = np.random.default_rng(0)
Xr = rng.integers(0, 6, size=(200, cfg["n_events"])).astype(np.float32)
ref["_iso_random"] = {"X": Xr.tolist(), "score": (-iso.score_samples(Xr)).tolist()}
seq = torch.tensor([[0,0,0,0,0,0,0,1,2,1], [1,2,1,1,3,4,3,4,3,4]])
from src.evaluate import DeepLog
m = DeepLog(47); m.load_state_dict({k: torch.tensor(v) for k, v in sd.items()}); m.eval()
with torch.no_grad(): ref["_lstm_logits"] = {"x": seq.tolist(), "y": m(seq).numpy().tolist()}
json.dump(ref, open(f"{SP}/reference.json", "w"))
print("reference saved")
