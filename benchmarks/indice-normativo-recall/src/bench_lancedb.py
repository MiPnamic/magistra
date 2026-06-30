#!/usr/bin/env python3
"""One LanceDB run: build an index variant on the first-N base slice, then measure
build/insert/disk/peak-RSS and, at query time, BOTH recall (vs exact truth) and
latency (plain and metadata-filtered). Prints a single RESULT:{json} line, the
same isolated-process protocol as round-1 (indice-normativo-scala).

Variants (real LanceDB index families):
  ivf_hnsw_flat : IvfHnswFlat  -- IVF + HNSW, full precision. The candidate.
  ivf_hnsw_sq   : IvfHnswSq    -- + 8-bit scalar quant. Production middle ground.
  ivf_rq        : IvfRq        -- 1-bit RaBitQ + full-precision rerank (refine).
"""
import argparse
import json
import math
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


def dir_size_mb(d):
    total = 0
    for root, _, files in os.walk(d):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return round(total / 1048576, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--variant", required=True,
                    choices=["ivf_hnsw_flat", "ivf_hnsw_sq", "ivf_rq"])
    ap.add_argument("--model", default="arctic-m")
    ap.add_argument("--datadir", default="data")
    ap.add_argument("--nprobes", type=int, default=20)
    ap.add_argument("--ef", type=int, default=100)
    ap.add_argument("--refine", type=int, default=10, help="refine_factor for rerank")
    ap.add_argument("--queries", type=int, default=0, help="cap query count (0=all)")
    args = ap.parse_args()

    tag = args.model
    base_path = f"{args.datadir}/base.{tag}.fbin"
    n_avail, dim = fbin_header(base_path)
    N = min(args.n, n_avail)
    datadir = f"{args.datadir}/_lance_{args.variant}_{N}"

    result = {
        "engine": "lancedb", "variant": args.variant, "n": N, "dim": dim,
        "nprobes": args.nprobes, "ef": args.ef, "refine": args.refine,
        "ok": False, "phase": "init", "error": None,
        "insert_ms": None, "index_build_ms": None,
        "recall_at_10": None, "recall_at_100": None,
        "q_p50_ms": None, "q_p95_ms": None, "q_filtered_p95_ms": None,
        "recall_at_10_filtered": None,
        "disk_mb": None, "peak_rss_mb": None,
    }
    try:
        import shutil
        shutil.rmtree(datadir, ignore_errors=True)
        import pyarrow as pa
        import lancedb

        base = read_fbin(base_path, count=N)
        tipo = np.load(f"{args.datadir}/base_tipo.{tag}.npy")[:N]
        queries = read_fbin(f"{args.datadir}/queries.{tag}.fbin")
        if args.queries:
            queries = queries[: args.queries]
        truth = np.load(f"{args.datadir}/truth.{tag}.{N}.npy")[: len(queries)]

        # ---- insert ----
        result["phase"] = "insert"
        t = time.time()
        db = lancedb.connect(datadir)
        flat = pa.array(base.reshape(-1), type=pa.float32())
        vec_col = pa.FixedSizeListArray.from_arrays(flat, dim)
        data = pa.table({
            "id": pa.array(np.arange(N, dtype=np.int64)),
            "tipo": pa.array(tipo.astype(np.int32)),
            "vector": vec_col,
        })
        tbl = db.create_table("items", data)
        result["insert_ms"] = round((time.time() - t) * 1000)

        # ---- index build ----
        result["phase"] = "index_build"
        parts = max(1, min(4096, round(math.sqrt(N))))
        itype = {"ivf_hnsw_flat": "IVF_HNSW_FLAT", "ivf_hnsw_sq": "IVF_HNSW_SQ",
                 "ivf_rq": "IVF_RQ"}[args.variant]
        result["num_partitions"] = parts
        kw = dict(metric="cosine", vector_column_name="vector", num_partitions=parts,
                  index_type=itype, m=20, ef_construction=300)
        if args.variant == "ivf_rq":
            kw["num_bits"] = 1  # 1-bit RaBitQ
        t = time.time()
        tbl.create_index(**kw)
        result["index_build_ms"] = round((time.time() - t) * 1000)

        # ---- query (recall + latency) ----
        result["phase"] = "query"
        K = 100
        approx = np.full((len(queries), K), -1, dtype=np.int64)
        lat = []
        for qi in range(len(queries)):
            qv = queries[qi]
            t0 = time.time()
            qb = tbl.search(qv).limit(K).nprobes(args.nprobes)
            if args.variant != "ivf_rq":
                qb = qb.ef(args.ef)
            if args.variant == "ivf_rq":
                qb = qb.refine_factor(args.refine)
            rows = qb.select(["id"]).to_list()
            lat.append((time.time() - t0) * 1000)
            ids = [r["id"] for r in rows]
            approx[qi, : len(ids)] = ids[:K]
        lat.sort()
        result["q_p50_ms"] = round(lat[len(lat) // 2], 2)
        result["q_p95_ms"] = round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 2)
        result["recall_at_10"] = round(recall_at_k(approx, truth, 10), 4)
        result["recall_at_100"] = round(recall_at_k(approx, truth, K), 4)

        # ---- filtered query: latency AND recall (legal domain filters by tipo/vigenza) ----
        # Filtered recall (vs exact KNN within the same tipo subset) reveals whether
        # the engine prefilters (recall holds) or postfilters (recall collapses).
        result["phase"] = "query_filtered"
        n_tipi = int(tipo.max()) + 1
        flat_lat = []
        fhits = 0
        fq = 0
        for qi in range(len(queries)):
            qv = queries[qi]
            c = qi % n_tipi
            t0 = time.time()
            qb = tbl.search(qv).where(f"tipo = {c}").limit(10).nprobes(args.nprobes)
            if args.variant != "ivf_rq":
                qb = qb.ef(args.ef)
            rows = qb.select(["id"]).to_list()
            flat_lat.append((time.time() - t0) * 1000)
            mask = np.where(tipo == c)[0]
            if len(mask) == 0:
                continue
            sims = base[mask] @ qv
            ex = mask[np.argsort(-sims)[:10]].tolist()
            fhits += len(set(r["id"] for r in rows) & set(ex))
            fq += min(10, len(ex))
        flat_lat.sort()
        result["q_filtered_p95_ms"] = round(flat_lat[min(len(flat_lat) - 1, int(0.95 * len(flat_lat)))], 2)
        result["recall_at_10_filtered"] = round(fhits / fq, 4) if fq else None

        result["disk_mb"] = dir_size_mb(datadir)
        result["ok"] = True
        result["phase"] = "done"
    except Exception as e:
        result["error"] = (str(e))[:300]
    finally:
        result["peak_rss_mb"] = peak_rss_mb()
        try:
            import shutil
            shutil.rmtree(datadir, ignore_errors=True)
        except Exception:
            pass
    print("RESULT:" + json.dumps(result))


if __name__ == "__main__":
    main()
