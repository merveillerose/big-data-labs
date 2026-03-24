#!/usr/bin/env python3
from pathlib import Path

import faiss
import numpy as np


def main() -> None:
    n = 10_000
    nq = 100
    d = 64
    k = 10

    rng = np.random.default_rng(123)
    xb = rng.standard_normal((n, d), dtype=np.float32)
    xq = rng.standard_normal((nq, d), dtype=np.float32)

    # Normalize once; then IP == cosine similarity.
    xb /= np.maximum(np.linalg.norm(xb, axis=1, keepdims=True), 1e-12)
    xq /= np.maximum(np.linalg.norm(xq, axis=1, keepdims=True), 1e-12)

    quantizer = faiss.IndexFlatIP(d)
    index = faiss.IndexIVFPQ(quantizer, d, 1024, 32, 8, faiss.METRIC_INNER_PRODUCT)
    index.train(xb)
    index.add(xb)
    index.nprobe = 64

    out_dir = Path("examples/indices")
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "ivfpq_10k_ip.faiss"
    faiss.write_index(index, str(index_path))

    reloaded = faiss.read_index(str(index_path))
    reloaded.nprobe = 64
    _, ids = reloaded.search(xq, k)

    print(f"Index saved to: {index_path}")
    print(f"Metric: IP (with normalized vectors)")
    print(f"Search results shape: {ids.shape}")
    print("Top-10 ids for each query:")
    for qi, row in enumerate(ids):
        print(f"q{qi:03d}: {row.tolist()}")


if __name__ == "__main__":
    main()
