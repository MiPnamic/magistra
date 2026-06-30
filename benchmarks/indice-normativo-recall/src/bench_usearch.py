#!/usr/bin/env python3
"""One USearch run: pure HNSW (full precision, f32) as an independent-implementation
cross-check on the LanceDB HNSW numbers. Same RESULT:{json} protocol.

Notes that are real properties, not omissions:
- USearch fuses graph construction into add(), so there is no separate index-build
  phase: index_build_ms IS the add time, insert_ms is null.
- USearch is a pure vector index with no metadata predicate, so q_filtered_p95_ms
  is null. In the legal domain (filter by vigenza/tipo) that is a genuine limit,
  and the point of putting it next to LanceDB.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from recall_lib import read_fbin, fbin_header, recall_at_k


def peak_rss_mb():
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM:"):
                return round(int(line.split()[1]) / 1024)
    except Exception:
        pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--model", default="arctic-m")
    ap.add_argument("--datadir", default="data")
    ap.add_argument("--connectivity", type=int, default=16, help="HNSW M")
    ap.add_argument("--ef-construction", type=int, default=300)
    ap.add_argument("--ef", type=int, default=100, help="expansion_search")
    ap.add_argument("--queries", type=int, default=0)
    args = ap.parse_args()

    tag = args.model
    base_path = f"{args.datadir}/base.{tag}.fbin"
    n_avail, dim = fbin_header(base_path)
    N = min(args.n, n_avail)
    save_path = f"{args.datadir}/_usearch_{N}.idx"

    result = {
        "engine": "usearch", "variant": "hnsw_flat_f32", "n": N, "dim": dim,
        "connectivity": args.connectivity, "ef": args.ef,
        "ok": False, "phase": "init", "error": None,
        "insert_ms": None, "index_build_ms": None,
        "recall_at_10": None, "recall_at_100": None,
        "q_p50_ms": None, "q_p95_ms": None, "q_filtered_p95_ms": None,
        "disk_mb": None, "peak_rss_mb": None,
    }
    try:
        from usearch.index import Index, MetricKind, ScalarKind

        base = read_fbin(base_path, count=N)
        queries = read_fbin(f"{args.datadir}/queries.{tag}.fbin")
        if args.queries:
            queries = queries[: args.queries]
        truth = np.load(f"{args.datadir}/truth.{tag}.{N}.npy")[: len(queries)]

        idx = Index(ndim=dim, metric=MetricKind.Cos, dtype=ScalarKind.F32,
                    connectivity=args.connectivity,
                    expansion_add=args.ef_construction,
                    expansion_search=args.ef)

        # ---- build (graph constructed during add) ----
        result["phase"] = "index_build"
        keys = np.arange(N, dtype=np.int64)
        t = time.time()
        idx.add(keys, base, log=False)
        result["index_build_ms"] = round((time.time() - t) * 1000)

        # ---- query (recall + latency), per-query for comparability ----
        result["phase"] = "query"
        K = 100
        approx = np.full((len(queries), K), -1, dtype=np.int64)
        lat = []
        for qi in range(len(queries)):
            t0 = time.time()
            m = idx.search(queries[qi], K)
            lat.append((time.time() - t0) * 1000)
            ks = m.keys.tolist()
            approx[qi, : len(ks)] = ks[:K]
        lat.sort()
        result["q_p50_ms"] = round(lat[len(lat) // 2], 2)
        result["q_p95_ms"] = round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 2)
        result["recall_at_10"] = round(recall_at_k(approx, truth, 10), 4)
        result["recall_at_100"] = round(recall_at_k(approx, truth, K), 4)

        result["phase"] = "save"
        idx.save(save_path)
        result["disk_mb"] = round(os.path.getsize(save_path) / 1048576, 1)
        result["ok"] = True
        result["phase"] = "done"
    except Exception as e:
        result["error"] = (str(e))[:300]
    finally:
        result["peak_rss_mb"] = peak_rss_mb()
        try:
            os.remove(save_path)
        except OSError:
            pass
    print("RESULT:" + json.dumps(result))


if __name__ == "__main__":
    main()
