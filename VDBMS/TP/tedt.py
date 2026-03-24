#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import time
import numpy as np
import faiss
import matplotlib.pyplot as plt

from utils import recall_at_k


# =========================
# CONFIG
# =========================
DATASET_DIR = "datasubset100k"
TOP_K = 10

DB_FILE = os.path.join(DATASET_DIR, "dataset_stemwiki_100000_384_norm.bin")
QUERY_FILE = os.path.join(DATASET_DIR, "queries_stemwiki_1000_384_norm.bin")
GT_FILE = os.path.join(DATASET_DIR, "gt_ids.npy")


# =========================
# UTILS
# =========================
def load_fvecs(path: str, dim: int) -> np.ndarray:
    data = np.fromfile(path, dtype=np.float32)
    return data.reshape(-1, dim)


def measure_qps(start_time: float, nq: int) -> float:
    return nq / (time.time() - start_time)


# =========================
# PART 0: BRUTE FORCE
# =========================
def brute_force_search(xb, xq, k):
    index = faiss.IndexFlatIP(xb.shape[1])
    index.add(xb)

    start = time.time()
    D, I = index.search(xq, k)
    qps = measure_qps(start, xq.shape[0])

    return I, qps


def run_part0(xb, xq):
    print("Running Part 0: Brute Force")

    pred_ids, qps = brute_force_search(xb, xq, TOP_K)
    np.save(GT_FILE, pred_ids)

    recall = recall_at_k(pred_ids, pred_ids, TOP_K)

    print(f"Brute QPS: {qps:.2f}")
    print(f"Sanity Recall@10: {recall:.4f}")

    return pred_ids, qps


# =========================
# PART 1: HNSW
# =========================
def build_hnsw(xb, M=24, efC=64):
    index = faiss.IndexHNSWFlat(xb.shape[1], M)
    index.hnsw.efConstruction = efC

    start = time.time()
    index.add(xb)
    build_time = time.time() - start

    return index, build_time


def evaluate_hnsw(index, xq, gt, ef_search_values):
    recalls, qps_list = [], []

    for ef in ef_search_values:
        index.hnsw.efSearch = ef

        start = time.time()
        _, I = index.search(xq, TOP_K)
        qps = measure_qps(start, xq.shape[0])

        recall = recall_at_k(I, gt, TOP_K)

        recalls.append(recall)
        qps_list.append(qps)

    return recalls, qps_list


# =========================
# PART 2: IVF
# =========================
def build_ivf(xb, nlist=1024):
    quantizer = faiss.IndexFlatIP(xb.shape[1])
    index = faiss.IndexIVFFlat(quantizer, xb.shape[1], nlist, faiss.METRIC_INNER_PRODUCT)

    index.train(xb)

    start = time.time()
    index.add(xb)
    build_time = time.time() - start

    return index, build_time


def evaluate_ivf(index, xq, gt, nprobe_values):
    recalls, qps_list = [], []

    for nprobe in nprobe_values:
        index.nprobe = nprobe

        start = time.time()
        _, I = index.search(xq, TOP_K)
        qps = measure_qps(start, xq.shape[0])

        recall = recall_at_k(I, gt, TOP_K)

        recalls.append(recall)
        qps_list.append(qps)

    return recalls, qps_list


# =========================
# PART 3: IVFPQ / IVFOPQ
# =========================
def build_ivfpq(xb, nlist=1024, m=32, nbits=8):
    quantizer = faiss.IndexFlatIP(xb.shape[1])
    index = faiss.IndexIVFPQ(quantizer, xb.shape[1], nlist, m, nbits)

    index.train(xb)

    start = time.time()
    index.add(xb)
    build_time = time.time() - start

    return index, build_time


def build_ivfopq(xb, nlist=1024, m=32, nbits=8):
    opq = faiss.OPQMatrix(xb.shape[1], m)
    quantizer = faiss.IndexFlatIP(xb.shape[1])
    index = faiss.IndexIVFPQ(quantizer, xb.shape[1], nlist, m, nbits)

    pipeline = faiss.IndexPreTransform(opq, index)

    pipeline.train(xb)

    start = time.time()
    pipeline.add(xb)
    build_time = time.time() - start

    return pipeline, build_time


def evaluate_index(index, xq, gt):
    start = time.time()
    _, I = index.search(xq, TOP_K)
    qps = measure_qps(start, xq.shape[0])

    recall = recall_at_k(I, gt, TOP_K)

    return recall, qps


def load_fvecs(path: str) -> np.ndarray:
    x = np.fromfile(path, dtype=np.float32)
    
    # première valeur = dimension
    d = int(x[0])
    
    # reshape avec (d + 1) car chaque vecteur = [dim | values]
    x = x.reshape(-1, d + 1)
    
    # supprimer la première colonne (dimension)
    return x[:, 1:]


# =========================
# CORRECTION DANS main()
# =========================

def main():
    xb = load_fvecs(DB_FILE)
    xq = load_fvecs(QUERY_FILE)

    dim = xb.shape[1]  # récup proprement la dimension

    if os.path.exists(GT_FILE):
        gt = np.load(GT_FILE)
    else:
        gt, qps_brut_force = run_part0(xb, xq)

    # -------- HNSW --------
    hnsw_index, _ = build_hnsw(xb)
    ef_vals = [10, 20, 40, 80, 160]
    recalls, qps = evaluate_hnsw(hnsw_index, xq, gt, ef_vals)

    # -------- IVF --------
    ivf_index, _ = build_ivf(xb)
    nprobe_vals = [10, 32, 64, 128, 256]
    ivf_recalls, ivf_qps = evaluate_ivf(ivf_index, xq, gt, nprobe_vals)

    # -------- IVFPQ --------
    ivfpq_index, _ = build_ivfpq(xb)
    ivfpq_recall, ivfpq_qps = evaluate_index(ivfpq_index, xq, gt)

    # -------- IVFOPQ --------
    ivfopq_index, _ = build_ivfopq(xb)
    ivfopq_recall, ivfopq_qps = evaluate_index(ivfopq_index, xq, gt)

    # -------- PLOT --------
    plt.figure()
    plt.plot(recalls, qps, label="HNSW")
    plt.plot(ivf_recalls, ivf_qps, label="IVF")
    plt.scatter([ivfpq_recall], [ivfpq_qps], label="IVFPQ")
    plt.scatter([ivfopq_recall], [ivfopq_qps], label="IVFOPQ")

    plt.xlabel("Recall@10")
    plt.ylabel("QPS")
    plt.legend()
    plt.title("QPS vs Recall")
    plt.grid()
    plt.savefig("comparison.png")
    plt.show()


if __name__ == "__main__":
    main()