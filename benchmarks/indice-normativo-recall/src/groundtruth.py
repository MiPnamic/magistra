#!/usr/bin/env python3
"""Exact top-k ground truth for index-recall, computed once per base size N.

Index recall asks: does the ANN index return the same neighbors as brute-force
exact KNN? So the ground truth is computed, not labeled, fully self-supervised
from the vectors. We do it on the GPU (cosine == dot for L2-normalized vectors),
chunked over the base so it is safe at any N within VRAM.

Output: truth.<model>.<N>.npy, int32 [n_queries, k] of exact neighbor ids
(ids are row indices into the first-N base slice, matching what the engines index).
"""
import argparse
import sys
import time

import numpy as np

from recall_lib import read_fbin, fbin_header


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="arctic-m")
    ap.add_argument("--datadir", default="data")
    ap.add_argument("--n", type=int, required=True, help="base slice size")
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--block", type=int, default=100000, help="base rows per GPU block")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import torch
    tag = args.model
    base_path = f"{args.datadir}/base.{tag}.fbin"
    n_avail, dim = fbin_header(base_path)
    N = min(args.n, n_avail)
    queries = read_fbin(f"{args.datadir}/queries.{tag}.fbin")
    qg = torch.from_numpy(queries).to(args.device)  # [Q, dim]
    Q = qg.shape[0]
    k = min(args.k, N)

    best_val = torch.full((Q, k), -1e30, device=args.device)
    best_idx = torch.full((Q, k), -1, dtype=torch.long, device=args.device)

    t = time.time()
    with open(base_path, "rb") as f:
        f.read(8)
        off = 0
        while off < N:
            cnt = min(args.block, N - off)
            blk = np.fromfile(f, dtype=np.float32, count=cnt * dim).reshape(cnt, dim)
            bg = torch.from_numpy(blk).to(args.device)
            sims = qg @ bg.T  # [Q, cnt]
            # merge this block's top-k with the running best
            cat_val = torch.cat([best_val, sims], dim=1)
            cat_idx = torch.cat([best_idx,
                                 torch.arange(off, off + cnt, device=args.device)
                                 .unsqueeze(0).expand(Q, cnt)], dim=1)
            tv, ti = torch.topk(cat_val, k, dim=1)
            best_val = tv
            best_idx = torch.gather(cat_idx, 1, ti)
            off += cnt
    torch.cuda.synchronize() if args.device == "cuda" else None
    truth = best_idx.cpu().numpy().astype(np.int32)
    out = f"{args.datadir}/truth.{tag}.{N}.npy"
    np.save(out, truth)
    print(f"exact top-{k} for {Q} queries over N={N} in {time.time()-t:.1f}s -> {out}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
