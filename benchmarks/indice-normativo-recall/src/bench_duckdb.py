#!/usr/bin/env python3
"""One DuckDB-VSS run. Same RESULT:{json} protocol as the others.

Why this engine is here: DuckDB's VSS extension builds its HNSW on the `usearch`
library, so its vector core is the same as bench_usearch.py. What DuckDB adds on
top is a full SQL engine, i.e. the native metadata prefilter that USearch lacks.
So the decision-relevant number here is the FILTERED query: does DuckDB push the
WHERE into the HNSW scan and keep recall (prefilter), or postfilter and lose it?

Persistence note: HNSW on a persistent (on-disk) DuckDB needs the experimental
flag `hnsw_enable_experimental_persistence`. For a desktop app shipping a prebuilt
index that is a real caveat, recorded in `persistence` below.
"""
import argparse
import json
import os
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
    ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--ef-construction", type=int, default=300)
    ap.add_argument("--ef", type=int, default=128, help="hnsw_ef_search")
    ap.add_argument("--queries", type=int, default=0)
    args = ap.parse_args()

    tag = args.model
    base_path = f"{args.datadir}/base.{tag}.fbin"
    n_avail, dim = fbin_header(base_path)
    N = min(args.n, n_avail)
    dbfile = f"{args.datadir}/_duck_{N}.duckdb"

    result = {
        "engine": "duckdb", "variant": "vss_hnsw", "n": N, "dim": dim,
        "m": args.m, "ef": args.ef, "persistence": "experimental",
        "ok": False, "phase": "init", "error": None,
        "insert_ms": None, "index_build_ms": None,
        "recall_at_10": None, "recall_at_100": None,
        "q_p50_ms": None, "q_p95_ms": None, "q_filtered_p95_ms": None,
        "recall_at_10_filtered": None,
        "disk_mb": None, "peak_rss_mb": None,
    }
    try:
        import duckdb
        import pyarrow as pa
        for p in (dbfile, dbfile + ".wal"):
            try:
                os.remove(p)
            except OSError:
                pass

        base = read_fbin(base_path, count=N)
        tipo = np.load(f"{args.datadir}/base_tipo.{tag}.npy")[:N]
        queries = read_fbin(f"{args.datadir}/queries.{tag}.fbin")
        if args.queries:
            queries = queries[: args.queries]
        truth = np.load(f"{args.datadir}/truth.{tag}.{N}.npy")[: len(queries)]

        con = duckdb.connect(dbfile)
        con.execute("INSTALL vss; LOAD vss;")
        con.execute("SET hnsw_enable_experimental_persistence=true;")

        # ---- insert (arrow bulk) ----
        result["phase"] = "insert"
        flat = pa.array(base.reshape(-1), type=pa.float32())
        vec = pa.FixedSizeListArray.from_arrays(flat, dim)
        at = pa.table({"id": pa.array(np.arange(N, dtype=np.int64)),
                       "tipo": pa.array(tipo.astype(np.int32)), "vec": vec})
        con.register("arrow_in", at)
        con.execute(f"CREATE TABLE t(id BIGINT, tipo INT, vec FLOAT[{dim}]);")
        t = time.time()
        con.execute("INSERT INTO t SELECT id, tipo, vec FROM arrow_in;")
        result["insert_ms"] = round((time.time() - t) * 1000)

        # ---- index build ----
        result["phase"] = "index_build"
        t = time.time()
        con.execute(f"CREATE INDEX h ON t USING HNSW(vec) "
                    f"WITH (metric='cosine', ef_construction={args.ef_construction}, M={args.m});")
        result["index_build_ms"] = round((time.time() - t) * 1000)
        con.execute(f"SET hnsw_ef_search={args.ef};")

        # ---- query (recall + latency) ----
        result["phase"] = "query"
        K = 100
        approx = np.full((len(queries), K), -1, dtype=np.int64)
        lat = []
        sql = (f"SELECT id FROM t ORDER BY array_cosine_distance(vec, ?::FLOAT[{dim}]) "
               f"LIMIT {K}")
        for qi in range(len(queries)):
            qv = queries[qi].tolist()
            t0 = time.time()
            rows = con.execute(sql, [qv]).fetchall()
            lat.append((time.time() - t0) * 1000)
            ids = [r[0] for r in rows]
            approx[qi, : len(ids)] = ids[:K]
        lat.sort()
        result["q_p50_ms"] = round(lat[len(lat) // 2], 2)
        result["q_p95_ms"] = round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 2)
        result["recall_at_10"] = round(recall_at_k(approx, truth, 10), 4)
        result["recall_at_100"] = round(recall_at_k(approx, truth, K), 4)

        # ---- filtered query: the decision-relevant axis for DuckDB ----
        # Ground truth for the filtered case is computed live: exact KNN within the
        # same tipo subset, so recall_at_10_filtered tells us prefilter vs postfilter.
        result["phase"] = "query_filtered"
        n_tipi = int(tipo.max()) + 1
        flat_lat = []
        fhits = 0
        fq = 0
        sqlf = (f"SELECT id FROM t WHERE tipo = ? "
                f"ORDER BY array_cosine_distance(vec, ?::FLOAT[{dim}]) LIMIT 10")
        for qi in range(len(queries)):
            qv = queries[qi]
            c = qi % n_tipi
            t0 = time.time()
            rows = con.execute(sqlf, [int(c), qv.tolist()]).fetchall()
            flat_lat.append((time.time() - t0) * 1000)
            got = [r[0] for r in rows]
            # exact top-10 within this tipo subset
            mask = np.where(tipo == c)[0]
            if len(mask) == 0:
                continue
            sims = base[mask] @ qv
            ex = mask[np.argsort(-sims)[:10]].tolist()
            fhits += len(set(got) & set(ex))
            fq += min(10, len(ex))
        flat_lat.sort()
        result["q_filtered_p95_ms"] = round(flat_lat[min(len(flat_lat) - 1, int(0.95 * len(flat_lat)))], 2)
        result["recall_at_10_filtered"] = round(fhits / fq, 4) if fq else None

        con.close()
        result["disk_mb"] = round(os.path.getsize(dbfile) / 1048576, 1)
        result["ok"] = True
        result["phase"] = "done"
    except Exception as e:
        result["error"] = (str(e))[:300]
    finally:
        result["peak_rss_mb"] = peak_rss_mb()
        for p in (dbfile, dbfile + ".wal"):
            try:
                os.remove(p)
            except OSError:
                pass
    print("RESULT:" + json.dumps(result))


if __name__ == "__main__":
    main()
