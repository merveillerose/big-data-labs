#!/usr/bin/env python3
import os
from pathlib import Path
import time

import numpy as np
from utils import recall_at_k


DATASET_DIR = Path("datasubset100k")
K = 10
BATCH_SIZE = 100
OUT_SUBDIR = f"gt_k{K}"
DB_NORM = "dataset_stemwiki_100000_384_norm.bin"
Q_NORM = "queries_stemwiki_1000_384_norm.bin"


def load_vector_bin(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        n = int(np.fromfile(f, dtype=np.int64, count=1)[0])
        d = int(np.fromfile(f, dtype=np.int64, count=1)[0])
        vec = np.fromfile(f, dtype=np.float32, count=n * d).reshape(n, d)
    return vec


def topk_ip_batch(xb: np.ndarray, xq: np.ndarray, k: int) -> np.ndarray:
    sims = xq @ xb.T
    part = np.argpartition(sims, -k, axis=1)[:, -k:]
    part_scores = np.take_along_axis(sims, part, axis=1)
    order = np.argsort(part_scores, axis=1)[:, ::-1]
    ids = np.take_along_axis(part, order, axis=1)
    return ids.astype(np.int64)


def compute_gt_ids(xb: np.ndarray, xq: np.ndarray, k: int, batch_size: int) -> np.ndarray:
    nq = xq.shape[0]
    gt = np.empty((nq, k), dtype=np.int64)
    for s in range(0, nq, batch_size):
        e = min(s + batch_size, nq)
        gt[s:e] = topk_ip_batch(xb, xq[s:e], k)
    return gt


def resolve_dataset_dir() -> Path:
    env_path = os.environ.get("TP_DATASET_DIR")
    if env_path:
        p = Path(env_path).expanduser()
        if p.exists():
            return p

    if DATASET_DIR.exists():
        return DATASET_DIR

    for cand in (
        Path("data/tp_binary_sets/subset_100k"),
        Path("subset_100k"),
        Path("datasubset100k"),
    ):
        if cand.exists():
            return cand

    raise FileNotFoundError(
        "Could not find dataset folder. Set TP_DATASET_DIR or edit DATASET_DIR in this file."
    )


def main() -> None:
    base_dir = resolve_dataset_dir()
    db_path = base_dir / DB_NORM
    q_path = base_dir / Q_NORM
    if not db_path.exists() or not q_path.exists():
        raise FileNotFoundError(
            f"Missing normalized vectors: {db_path} or {q_path}. "
            "Run examples/prepare_normalized_ip_bins.py first."
        )

    xb = load_vector_bin(db_path).astype(np.float32)
    xq = load_vector_bin(q_path).astype(np.float32)

    t0 = time.perf_counter()
    gt_ids = compute_gt_ids(xb, xq, K, BATCH_SIZE)
    dt = time.perf_counter() - t0
    qps = xq.shape[0] / dt

    out_dir = base_dir / OUT_SUBDIR
    out_file = out_dir / "gt_ids.npy"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_file, gt_ids)
    recall_self = recall_at_k(gt_ids, gt_ids, K)

    print("Brute-force GT done")
    print(f"dataset_dir: {base_dir}")
    print(f"db shape: {xb.shape}, query shape: {xq.shape}")
    print(f"metric: IP (input vectors already normalized), k: {K}, batch_size: {BATCH_SIZE}")
    print(f"time_sec: {dt:.6f}, qps: {qps:.2f}")
    print(f"recall@{K} sanity check vs itself: {recall_self:.4f}")
    print(f"saved: {out_file}")


if __name__ == "__main__":
    main()
