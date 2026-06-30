"""Shared helpers: .fbin IO and recall@k against exact ground truth."""
import struct
import numpy as np


def read_fbin(path, count=None):
    """Read an ANN-benchmarks .fbin (uint32 n, uint32 dim, then float32 rows).
    If count is given, read only the first `count` rows (memory-cheap slicing)."""
    with open(path, "rb") as f:
        n, dim = struct.unpack("<II", f.read(8))
        if count is not None:
            n = min(n, count)
        arr = np.fromfile(f, dtype=np.float32, count=n * dim).reshape(n, dim)
    return arr


def fbin_header(path):
    with open(path, "rb") as f:
        n, dim = struct.unpack("<II", f.read(8))
    return n, dim


def recall_at_k(approx_ids, truth_ids, k):
    """Mean fraction of the exact top-k that the approximate top-k recovered.
    approx_ids, truth_ids: int arrays [n_queries, >=k]. This is standard ANN
    recall@k (overlap), NOT retrieval relevance: ground truth is exact KNN."""
    q = truth_ids.shape[0]
    hits = 0
    for i in range(q):
        truth = set(truth_ids[i, :k].tolist())
        approx = approx_ids[i, :k].tolist()
        hits += sum(1 for a in approx if a in truth)
    return hits / (q * k)
