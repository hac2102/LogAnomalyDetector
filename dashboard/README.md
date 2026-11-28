# Log Anomaly Clustering — dashboard

Static site: results of the HDFS log anomaly detection project and a live demo that runs the
trained models (Isolation Forest, DeepLog-style LSTM, KMeans incident clusters) in the browser.

- `public/data/model.json` — trained weights exported from the Colab notebook
- `public/js/detector.js` — JavaScript port of `src/inference.py`, checked to give identical outputs
- Deploy: `vercel --prod` from this folder (no build step)
