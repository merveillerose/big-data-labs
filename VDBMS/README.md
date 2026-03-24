# Vector Search with Faiss

Benchmarks on approximate nearest neighbor search using Faiss (CPU).

## Files
- `notebook_complet.ipynb` – End‑to‑end experiments: HNSW, IVF, IVFPQ, IVFOPQ; recalls vs QPS; parameter sweeps.
- `notebook.ipynb` – Intermediate variant (kept for reference).
- Generated plots: `plot_comparison_final.png`, `plot_ivfpq_ivfopq_sweep.png`, `plot_hnsw_efSearch.png`, `plot_hnsw_M_sweep.png`, `plot_ivf_nprobe.png`, etc.

## Data
Binary datasets live in `Data_utils/data/` (large, ignored by git). Keep them locally or document a download source before sharing the repo.

## Environment
```bash
python -m venv .venv
.venv\Scripts\activate
pip install faiss-cpu hnswlib numpy pandas matplotlib
```

## Running
Open `notebook_complet.ipynb` in Jupyter/Lab and execute all cells. Plots are generated in the same folder.
