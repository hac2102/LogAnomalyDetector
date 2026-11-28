%%writefile README.md
# Log Anomaly Detection on HDFS logs

Raw system logs in -> for every HDFS block: **normal / anomaly**, the first log line that looked wrong,
and the **incident type** it resembles (or **NEW PATTERN** if a line matches nothing seen in training).

Everything is in one notebook, `Log_Anomaly_Detection.ipynb`, which runs top to bottom in Google Colab and
writes the reusable code to `src/`.

## Pipeline

```
raw HDFS log (11,175,629 lines)
  -> mask ids / IPs / numbers, Drain parsing          -> 46 event templates
  -> group by block id (575,061 blocks, 2.93% anomalous)
       -> event-count vector  -> Isolation Forest      (unsupervised)
       -> event sequence      -> DeepLog-style LSTM    (learns normal event order)
  -> flagged blocks -> KMeans incident clusters
  -> inference on raw lines: verdict, surprising event, incident type / NEW PATTERN
```

| File | Purpose |
|---|---|
| `src/load_logs.py`, `src/parse_logs.py` | load the 2k sample, Drain parsing (validation against Loghub's reference parse) |
| `src/features.py` | stream the full log, run Drain once per distinct masked line, build per-block counts and sequences |
| `src/evaluate.py` | all model variants, random and chronological splits, repeated runs |
| `src/incident_clusters.py` | clustering fitted on the past, evaluated on the future, "seen before" distance |
| `src/inference.py` | `LogAnomalyDetector`: raw log lines in, per-block verdict out |
| `models/detector_config.json` | which saved models, thresholds, top-g and cluster names inference uses |
| `results/` | `summary_table.csv`, `eval_runs.json` (all 50 runs), `cluster_table.csv`, figures |

## How to run

1. Put the HDFS_v1 zip from [Loghub](https://github.com/logpai/loghub) on Google Drive
   (default path `MyDrive/HDFS_v1_dataset.zip`, editable in Section 1).
2. Open the notebook in Colab, Runtime -> Run all. A GPU is optional.
   On CPU the first full run takes about 1.5 hours (50 experiments, about 45 minutes of it);
   later runs reuse the parsed data and the saved experiment results.
3. To analyse your own log lines, paste them into `my_logs` in Section 8.

Library versions are pinned in `requirements.txt`.

## Evaluation protocol

* **Two splits.** `random`: stratified 70/30 (different blocks per seed). `chrono`: blocks in order of first
  appearance in the log; the earliest 70% train (56% fit + 14% validation), the latest 30% test.
* **5 repeats** of every experiment, reported as mean ± std. Under `chrono` the split is fixed, so the ±
  reflects training randomness only.
* **All tuning on validation** (Isolation Forest settings and threshold, LSTM top-g, number of clusters).
  The test part of each split is used once, for the reported numbers.

## Results (test F1, mean ± std over 5 runs)

| Model | Labels used for training | Random split | Chronological split |
|---|---|---|---|
| Isolation Forest, original settings | none | 0.683 ± 0.007 | 0.667 ± 0.000 |
| Isolation Forest, tuned on validation | none | 0.821 ± 0.003 | 0.740 ± 0.082 |
| **DeepLog-style LSTM, trained on normal blocks** | which blocks are normal | **0.848 ± 0.004** | **0.821 ± 0.015** |
| DeepLog-style LSTM, trained on all blocks | none | 0.623 ± 0.013 | 0.576 ± 0.006 |
| Random Forest (supervised reference) | full labels | 0.998 ± 0.000 | 0.999 ± 0.000 |

* The LSTM trained on normal blocks beats the **tuned** Isolation Forest in 5/5 random runs (+0.027 F1)
  and 4/5 chronological runs (+0.081 F1). Recall stays at 0.82 on the later period.
* Tuning the baseline matters: it lifts the Isolation Forest from 0.68 to 0.82 (random split), so the
  LSTM's advantage is much smaller than against the untuned baseline. The tuned baseline is unstable over
  time: on the chronological split its F1 ranges from 0.689 to 0.886 depending on the run.
* **Without label filtering the LSTM loses about 0.22-0.25 F1.** It needs to know which blocks are normal,
  so it is *semi-supervised*, not fully unsupervised. The fully unsupervised Isolation Forest is the better
  label-free model here.
* The supervised Random Forest (~0.999) shows that the event counts carry almost all the information; the
  difficulty is detecting anomalies without labels.

**Final detectors** (trained on the chronological training period, tested once on the latest 30% of blocks):
LSTM P 0.860 / R 0.817 / F1 0.838 (g = 9); tuned Isolation Forest P 0.824 / R 0.620 / F1 0.707.
On 300 real test-period blocks (150 anomalous, 150 normal), 128 were flagged, all of them truly anomalous.

## Other checks

| Check | Result |
|---|---|
| Drain vs Loghub reference parse (2k sample) | purity 1.000; 16 templates vs 14 reference events (one event split by Drain on the sample) |
| Template matching at inference vs training parse | 5,000/5,000 blocks identical (1,000 anomalous, 4,000 normal); 0 unmatched lines |
| Overfitting, LSTM | false-alarm rate on normal blocks 0.13% (trained on) vs 0.29% (never seen) |
| Overfitting, Isolation Forest | recall 0.55 (fit period) vs 0.62 (test period); precision falls from 0.98 to 0.82 as the anomaly rate drops from 3.4% to 2.2% |

## Incident clusters

KMeans on log-scaled counts of the blocks flagged by the final Isolation Forest, fitted on distinct vectors
(HDFS repeats the same vectors thousands of times). k was chosen on the validation period: purity was flat
from k = 2 to 10, so the smallest, **k = 2**, was kept.

| Cluster | Defined by | Past: blocks, % truly anomalous | Future: blocks, % truly anomalous |
|---|---|---|---|
| 1 | write exceptions (`writeBlock ... received exception`) | 4,766, 100.0% | 1,669, 100.0% |
| 0 | completed writes and deletes (`addStoredBlock`, `Deleting block`) | 4,202, 69.1% | 1,130, 56.5% |

The exception cluster held up perfectly on unseen data. The other cluster mixes real anomalies with false
alarms, and its share of false alarms grew over time. **Seen before:** 95.1% of future alerts exactly repeat
a past flagged pattern (84.4% of them real anomalies); the 138 new variants were only 43.5% real anomalies, so
distance to past patterns is descriptive, not a novelty score.

## Limitations

* **One dataset.** HDFS is very repetitive: 597 distinct count vectors in 575,061 blocks, and 99.9% of
  chronological test blocks have an exact twin in training. The results show generalisation to new blocks of
  the same system over about 39 hours, not to new kinds of failures or other systems (e.g. BGL, future work).
* The best LSTM uses normal-block labels for training (semi-supervised).
* Thresholds, top-g and settings are tuned with labels on a validation split; a real deployment needs a small
  labelled sample for this.
* The NEW PATTERN path is demonstrated, not evaluated: every real HDFS line matches a learned template.
* Drain splits one reference event on the 2k sample; 46 templates on the full log is more than the ~29
  reference events (harmless for counting).
* Cluster names are generated from each cluster's most over-represented events; the tag uses past purity.
