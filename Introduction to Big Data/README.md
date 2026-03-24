# Introduction to Big Data – Spark Labs

Two notebooks exploring Spark RDD and Spark SQL on textual and log data.

## Files
- `TP1/tp1.ipynb` – Shakespeare corpus: cleaning, word count, stop‑words, simple and extended inverted index with multiple aggregation strategies.
- `TP2/TP2.ipynb` – Wikimedia logs: RDD exploration, top pages/projects, unique words, and equivalent Spark SQL queries.

## Environment
```bash
python -m venv .venv
.venv\Scripts\activate
pip install pyspark findspark nltk
python -m nltk.downloader stopwords
```

## Running
- Launch Jupyter in `Introduction to Big Data`.
- Execute cells top to bottom; datasets are downloaded on the fly from Gutenberg or provided log files.
