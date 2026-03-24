# Time Series Labs

Notebooks on classification and anomaly detection for time‑series data.

## Files
- `big_data_ai_lab_2.ipynb` – DTW and Euclidean distances, kNN, simple neural nets, and visual exploration of classes.
- `anomaly-detection-tutorial-main/` – Tutorial pack with multiple notebooks (`notebooks/`) and an `environment.yml` for reproducible setup.

## Environment (lab 2)
```bash
python -m venv .venv
.venv\Scripts\activate
pip install numpy pandas matplotlib seaborn fastdtw scikit-learn torch tqdm
```

## Environment (anomaly detection tutorial)
```bash
cd anomaly-detection-tutorial-main
conda env create -f environment.yml   # or: pip install -r requirements.txt
```

## Running
- Open the notebooks with Jupyter/Lab and run all cells; no stored error outputs remain.
