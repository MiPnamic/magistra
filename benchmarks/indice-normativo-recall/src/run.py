#!/usr/bin/env python3
"""Sweep runner for the index-recall benchmark. For each base size N it first
builds the exact-KNN ground truth (one GPU pass, cached), then runs each engine
variant in an isolated process and records the single RESULT:{json} line. Results
are written after every run so a late crash never loses collected points. Same
discipline as round-1 (indice-normativo-scala/run.mjs), in Python.

Config via env:
  RECALL_N=100000,250000,500000   the base sizes to sweep
  MODEL=arctic-m
  NPROBES=32 EF=128 REFINE=16     fixed operating point across the sweep
  TIMEOUT_S=3600
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # benchmark root; data/ lives here, scripts in src/
PY = sys.executable
MODEL = os.environ.get("MODEL", "arctic-m")
NS = [int(x) for x in os.environ.get("RECALL_N", "100000,250000,500000").split(",")]
NPROBES = os.environ.get("NPROBES", "32")
EF = os.environ.get("EF", "128")
REFINE = os.environ.get("REFINE", "16")
TIMEOUT = int(os.environ.get("TIMEOUT_S", "3600"))

LANCE_VARIANTS = ["ivf_hnsw_flat", "ivf_hnsw_sq", "ivf_rq"]
results = []


def run(cmd):
    started = time.time()
    try:
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=TIMEOUT)
        out = p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or "") + (e.stderr or "")
        return None, round(time.time() - started), "timeout"
    line = next((l for l in out.splitlines() if l.startswith("RESULT:")), None)
    wall = round(time.time() - started)
    if line:
        return json.loads(line[7:]), wall, None
    return None, wall, "crash: " + out.strip().splitlines()[-1][:160] if out.strip() else "crash"


def cell(v):
    return "n/d" if v is None else v


def write_report():
    rows = []
    for r in results:
        rows.append(
            f"| {r['engine']}/{r.get('variant','')} | {r['n']:,} | "
            f"{'ok' if r['ok'] else r['phase'].upper()} | "
            f"{cell(r.get('recall_at_10'))} | {cell(r.get('recall_at_100'))} | "
            f"{cell(r.get('recall_at_10_filtered'))} | "
            f"{cell(r.get('index_build_ms'))} | {cell(r.get('q_p95_ms'))} | "
            f"{cell(r.get('q_filtered_p95_ms'))} | {cell(r.get('disk_mb'))} | "
            f"{cell(r.get('peak_rss_mb'))} | {cell(r.get('wall_s'))} |"
        )
    md = f"""# Risultati: indice normativo (recall)

Embedding reali ({MODEL}, 768-dim, L2-normalizzati) del corpus normativo italiano.
Ground truth: KNN esatto (forza bruta su GPU). Operating point fisso:
nprobes={NPROBES}, ef={EF}, refine_factor={REFINE} (RaBitQ). Ogni run e' un processo
isolato. recall@k e' overlap con il KNN esatto, NON rilevanza di retrieval.

| motore/variante | N | esito | recall@10 | recall@100 | recall@10 filtr | build ms | query p95 ms | query filtrata p95 ms | disco MB | peak RSS MB | wall s |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

_recall@10 filtr e' la recall sotto filtro per tipo atto, contro il KNN esatto nel
sottoinsieme filtrato: distingue il prefilter (recall tiene) dal postfilter (crolla).
USearch e' HNSW puro senza prefilter su metadato: colonna filtrata n/d per natura._
"""
    open(os.path.join(HERE, "..", "REPORT.md"), "w").write(md)
    json.dump(results, open(os.path.join(HERE, "..", "results.json"), "w"), indent=2)


for n in NS:
    sys.stderr.write(f"\n>>> ground truth N={n} ...\n")
    gt, gw, gerr = run([PY, "src/groundtruth.py", "--model", MODEL, "--n", str(n)])
    # groundtruth.py prints to stderr, not a RESULT line; just check the file exists
    truth_file = os.path.join(HERE, "..", "data", f"truth.{MODEL}.{n}.npy")
    # groundtruth caps N at availability; find the actual file
    for variant in LANCE_VARIANTS:
        sys.stderr.write(f">>> lancedb/{variant} N={n} ...\n")
        r, wall, err = run([PY, "src/bench_lancedb.py", "--n", str(n), "--variant", variant,
                            "--model", MODEL, "--nprobes", NPROBES, "--ef", EF,
                            "--refine", REFINE])
        if r is None:
            r = {"engine": "lancedb", "variant": variant, "n": n, "ok": False,
                 "phase": err or "crash"}
        r["wall_s"] = wall
        results.append(r)
        write_report()
        sys.stderr.write(f"    {'OK' if r.get('ok') else 'FAIL'} r@10={r.get('recall_at_10')} "
                         f"build={r.get('index_build_ms')}ms q_p95={r.get('q_p95_ms')}ms\n")

    sys.stderr.write(f">>> usearch N={n} ...\n")
    r, wall, err = run([PY, "src/bench_usearch.py", "--n", str(n), "--model", MODEL, "--ef", EF])
    if r is None:
        r = {"engine": "usearch", "variant": "hnsw_flat_f32", "n": n, "ok": False,
             "phase": err or "crash"}
    r["wall_s"] = wall
    results.append(r)
    write_report()
    sys.stderr.write(f"    {'OK' if r.get('ok') else 'FAIL'} r@10={r.get('recall_at_10')} "
                     f"build={r.get('index_build_ms')}ms q_p95={r.get('q_p95_ms')}ms\n")

    sys.stderr.write(f">>> duckdb N={n} ...\n")
    r, wall, err = run([PY, "src/bench_duckdb.py", "--n", str(n), "--model", MODEL, "--ef", EF])
    if r is None:
        r = {"engine": "duckdb", "variant": "vss_hnsw", "n": n, "ok": False,
             "phase": err or "crash"}
    r["wall_s"] = wall
    results.append(r)
    write_report()
    sys.stderr.write(f"    {'OK' if r.get('ok') else 'FAIL'} r@10={r.get('recall_at_10')} "
                     f"r@10_filt={r.get('recall_at_10_filtered')} build={r.get('index_build_ms')}ms\n")

sys.stderr.write("\nDONE. See REPORT.md\n")
