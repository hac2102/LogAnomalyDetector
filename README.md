# Log Anomaly Clustering for Debugging

**Live demo:** https://log-anomaly-dashboard.vercel.app

Raw HDFS system logs in. For every block of work, the system tells you:

1. **Is something wrong?** Normal or anomaly.
2. **Why?** The first log event that broke the expected pattern.
3. **Have we seen this before?** The incident type it belongs to, or **NEW PATTERN** for a line format never seen in training.

The best detector, a DeepLog-style LSTM, reaches a test **F1 of 0.848** on a random split and **0.821** on a chronological (train-on-past, test-on-future) split. The trained models also run entirely in the browser on the **[live dashboard](https://log-anomaly-dashboard.vercel.app)**, where you can paste raw log lines and analyse them.

---

## Contents

- [Dataset](#dataset)
- [Pipeline](#pipeline)
- [Results](#results)
- [Incident clusters](#incident-clusters)
- [Live dashboard](#live-dashboard)
- [Repository structure](#repository-structure)
- [How to run](#how-to-run)
- [Analyse your own log lines](#analyse-your-own-log-lines)
- [Limitations and future work](#limitations-and-future-work)
- [Authors](#authors)

---

## Dataset

[HDFS_v1](https://github.com/logpai/loghub) from the Loghub collection: logs from a Hadoop cluster over about 39 hours, with a Normal/Anomaly label for every block.

| Property | Value |
|---|---|
| Raw log lines | 11,175,629 (1.58 GB) |
| Blocks (samples) | 575,061 |
| Anomalous blocks | 16,838 (2.93%) |
| Event templates (Drain) | 46 |
| Distinct event-count vectors | 597 |

The dataset is **not included** in this repository because of its size. Download it from [Loghub](https://github.com/logpai/loghub) (see [How to run](#how-to-run)).

## Pipeline

```
raw HDFS log (11,175,629 lines)
  -> mask block ids / IPs / numbers, Drain parsing      -> 46 event templates
  -> group lines by block id (575,061 blocks, 2.93% anomalous)
       -> event-count vector  -> Isolation Forest      (unsupervised baseline)
       -> event sequence      -> DeepLog-style LSTM    (learns which event normally comes next)
  -> flagged blocks -> KMeans incident clusters
  -> inference on raw lines: verdict, first surprising event, incident type / NEW PATTERN
```

| Stage | Method |
|---|---|
| **Parsing** | Block IDs, IPs and numbers are masked, then [Drain](https://github.com/logpai/Drain3) groups lines into templates. Drain runs once per distinct masked line (cached), so the full log parses in minutes. Validated against Loghub's reference parse: **purity 1.000**. |
| **Isolation Forest** | Event-count vectors, no labels. Settings (scaling, samples per tree, features per tree) and the alert threshold are tuned on a validation split over a 12-configuration grid. |
| **DeepLog-style LSTM** | Embedding (32) → 2 × LSTM (64) → next-event scores over a 10-event window. A block is flagged when an actual event is not in the top *g* = 9 predictions; that event explains the alert. Trained on distinct windows weighted by frequency (about 3 min on CPU). |
| **Clustering** | KMeans on distinct log-scaled count vectors of flagged blocks; *k* chosen on the validation period (*k* = 2). |
| **Inference** | Each line is masked and matched to the 46 templates with regular expressions (most specific first). Lines matching no template are reported as NEW PATTERN. |

### Evaluation protocol

HDFS repeats the same patterns so often that a plain random split can overstate results, so the evaluation is deliberately strict:

- **Two splits.** *Random*: stratified 70/30, different blocks per seed. *Chronological*: blocks ordered by first appearance; the earliest 56% fit, the next 14% validation, the latest 30% test.
- **5 repeats** of every experiment, 50 runs in total, reported as mean ± std.
- **All tuning on validation only** (thresholds, Isolation Forest settings, *g*, number of clusters). The test part is used once.
- **Clusters judged on future data** they never saw.

## Results

Test F1 on the anomalous class, mean ± std over 5 runs per split:

| Model | Labels used | Random split | Chronological split |
|---|---|---|---|
| Isolation Forest, original settings | none | 0.683 ± 0.007 | 0.667 ± 0.000 |
| Isolation Forest, tuned on validation | none | 0.821 ± 0.003 | 0.740 ± 0.082 |
| **DeepLog-style LSTM, trained on normal blocks** | normal blocks | **0.848 ± 0.004** | **0.821 ± 0.015** |
| DeepLog-style LSTM, trained on all blocks | none | 0.623 ± 0.013 | 0.576 ± 0.006 |
| Random Forest (supervised reference) | all | 0.998 ± 0.000 | 0.999 ± 0.000 |

- The LSTM beats the **tuned** Isolation Forest in **9 of 10** paired runs (5/5 random, 4/5 chronological) and is far more stable over time (F1 0.808–0.838 vs 0.689–0.886).
- Without label filtering, the LSTM loses about 0.2 F1, because anomalous training blocks teach it that anomalous sequences are normal. It is **semi-supervised**, not fully unsupervised.
- The supervised Random Forest (~0.999) shows that the features carry the signal. The hard part is detecting anomalies **without** labels.

**Final detectors**, trained on the past and tested once on the latest 30% of blocks:

| Detector | Precision | Recall | F1 |
|---|---|---|---|
| LSTM (*g* = 9) | 0.860 | 0.817 | **0.838** |
| Tuned Isolation Forest | 0.824 | 0.620 | 0.707 |

| Check | Result |
|---|---|
| Inference parsing vs training parse | 5,000 / 5,000 blocks identical, 0 unmatched lines |
| Alerts on 300 unseen test blocks | 128 / 128 were real anomalies |
| Overfitting (LSTM false-alarm rate) | 0.13% on seen blocks vs 0.29% on unseen blocks |

## Incident clusters

| Cluster | Defined by | Past: blocks, % anomalous | Future: blocks, % anomalous |
|---|---|---|---|
| 1 | Write exceptions (`writeBlock ... received exception`) | 4,766, 100.0% | 1,669, 100.0% |
| 0 | Completed writes and deletes (`addStoredBlock`, `Deleting block`) | 4,202, 69.1% | 1,130, 56.5% |

The write-exception cluster held up perfectly on unseen future data, so its alerts can be trusted without further checking. 95.1% of future alerts exactly repeated a past flagged pattern.

## Live dashboard

**https://log-anomaly-dashboard.vercel.app**

- Results charts and tables computed from the 50 saved runs.
- Incident types with their purity on past and future data.
- **Live demo**: paste raw HDFS log lines and get the verdict, the first surprising event, the Isolation Forest score and the incident type. The example blocks are hand-written illustrations; real HDFS lines can be pasted too.

Everything runs **in the browser**. The trained models were exported to JSON (`dashboard/public/data/model.json`, 877 KB), and the inference code was ported to JavaScript (`dashboard/public/js/detector.js`). A parity test confirms the browser gives the same answers as Python: Isolation Forest scores match scikit-learn to 1.1 × 10⁻¹⁶, LSTM scores match PyTorch to 8.3 × 10⁻⁷, and all demo verdicts are identical.

## Repository structure

```
LogAnomalyDetector/
├── Log_Anomaly_Detection.ipynb   # the full pipeline; runs top to bottom in Google Colab
├── src/                          # modules written by the notebook (%%writefile)
│   ├── load_logs.py              # load the 2k sample
│   ├── parse_logs.py             # Drain parsing and validation against Loghub's reference
│   ├── features.py               # masking, full-log parsing, per-block counts and sequences
│   ├── evaluate.py               # splits, Isolation Forest, LSTM, Random Forest, 50-run harness
│   ├── incident_clusters.py      # clustering fitted on the past, evaluated on the future
│   └── inference.py              # LogAnomalyDetector: raw log lines in, verdicts out
├── dashboard/                    # static website deployed on Vercel
│   ├── public/                   # index.html, css/, js/ (app.js, detector.js), data/ (model, results)
│   ├── tools/                    # export.py (models -> JSON), parity.mjs (JS vs Python check)
│   └── vercel.json
└── requirements.txt
```

The notebook also creates `data/`, `models/` and `results/` folders on Google Drive. They are not included here because they are large and can be regenerated.

## How to run

1. Download **HDFS_v1** from [Loghub](https://github.com/logpai/loghub) and put the zip on Google Drive at `MyDrive/HDFS_v1_dataset.zip` (the path can be changed in Section 1 of the notebook).
2. Open `Log_Anomaly_Detection.ipynb` in Google Colab, then **Runtime → Run all**. A GPU is optional.
3. The first full run takes about **1.5 hours on CPU** (the 50 experiments take about 45 minutes). Later runs reuse the parsed data and saved results from Drive and finish much faster.

To run the dashboard locally:

```bash
cd dashboard/public && python3 -m http.server 8000
```

Then open http://localhost:8000. To deploy your own copy, run `vercel --prod` from the `dashboard/` folder (no build step).

## Analyse your own log lines

In the notebook (Section 8), or in any session after the models are trained:

```python
from src import inference

det = inference.LogAnomalyDetector(".")      # loads models/detector_config.json and the saved models

my_logs = """081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_-3042517788390111672 src: /10.250.19.102:54106 dest: /10.250.19.102:50010
081109 203520 145 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_-3042517788390111672 terminating"""

inference.report(det.predict(my_logs.splitlines()))
```

Keep the log lines inside triple quotes (`"""`). Otherwise Python tries to read them as code and fails with a `SyntaxError`.

## Limitations and future work

- **One dataset.** 99.9% of chronological test blocks have an exact twin in training, so the results show generalisation to new blocks of the same system, not to new failure types or other systems.
- **Labels are still needed.** The best LSTM uses normal-block labels for training, and all thresholds are tuned on a labelled validation split.
- **Coarse incident types.** Only two clusters held up on unseen data. The NEW PATTERN path is demonstrated, not evaluated, because every real HDFS line matches a learned template.
- **Future work:** a second, more varied dataset (BGL), template embeddings that generalise across systems, and a streaming service with an incident database and alerts.

## Authors

**Twisha Jain** (1024031069) and **Humza Ali Choudhri** (1024031070)
Machine Learning (UCS501), Department of Computer Science and Engineering, Thapar Institute of Engineering & Technology, Patiala.
Under the guidance of **Dr. Shekhar Malik**.
