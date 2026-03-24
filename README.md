# Option Big Data Labs

Collection of semester lab notebooks covering distributed processing with Spark, time‑series classification, and vector search with Faiss. All notebooks are cleaned (no stored error outputs).

## Repository map
- `Introduction to Big Data/TP1/tp1.ipynb` – Text analytics with Spark RDD (word count, inverted index).
- `Introduction to Big Data/TP2/TP2.ipynb` – Web log analytics with Spark RDD + SQL.
- `Time series/big_data_ai_lab_2.ipynb` – Time‑series classification (DTW, kNN, simple NN).
- `Time series/anomaly-detection-tutorial-main/` – Full anomaly‑detection tutorial (notebooks + `environment.yml`).
- `VDBMS/notebook_complet.ipynb` – Vector search benchmarks with Faiss (HNSW, IVF, IVFPQ, IVFOPQ).
- `VDBMS/notebook.ipynb` – Intermediate version kept for reference.

## Quick setup
- Python 3.11+
- JDK 11+ with `JAVA_HOME` set (needed for PySpark).
- Create a virtualenv at the repo root and install per‑area deps as described in each sub‑README.
- Large binary data under `VDBMS/Data_utils/data/` is kept locally and ignored by git.

## Visual highlights
![Method comparison](VDBMS/plot_comparison_final.png)
![IVFPQ vs IVFOPQ sweep](VDBMS/plot_ivfpq_ivfopq_sweep.png)
![HNSW efSearch sweep](VDBMS/plot_hnsw_efSearch.png)
