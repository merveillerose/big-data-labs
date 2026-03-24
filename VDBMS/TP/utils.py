#!/usr/bin/env python3
import numpy as np


def recall_at_k(pred_ids: np.ndarray, gt_ids: np.ndarray, k: int) -> float:
    pred = np.asarray(pred_ids, dtype=np.int64)
    gt = np.asarray(gt_ids, dtype=np.int64)
    if pred.ndim != 2 or gt.ndim != 2:
        raise ValueError("pred_ids and gt_ids must be 2D arrays of shape (nq, k_or_more).")
    if pred.shape[0] != gt.shape[0]:
        raise ValueError("pred_ids and gt_ids must have the same number of queries.")

    vals = []
    for p, g in zip(pred, gt):
        vals.append(len(set(map(int, p[:k])).intersection(map(int, g[:k]))) / float(k))
    return float(np.mean(vals))
