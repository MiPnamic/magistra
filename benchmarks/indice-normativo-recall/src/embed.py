#!/usr/bin/env python3
"""Embed chunks.jsonl into base + query vector files (.fbin).

One-time precompute, deliberately OUTSIDE the timed benchmark: the engine timings
must not include embedding cost, the vectors must be reproducible, and the same
output feeds every engine and (by swapping --model) the later embedder comparison.

Design choices that matter for an honest index-recall benchmark:

- Deterministic shuffle of the corpus, so a "first N" slice taken by the sweep is
  a representative sample of Italian legislation, not all-from-one-act.
- A FIXED held-out query set (default 500 articles), excluded from the base, so
  every N in the sweep is queried with the same vectors and recall is comparable
  across scales. Queries are real article vectors (label-free); see README Limiti.
- arctic-m needs the gte xformers path disabled (no xformers wheel on Blackwell)
  and the `query:` prompt on the query side only.

.fbin layout (the ANN-benchmarks convention): uint32 n, uint32 dim, then n*dim
float32 row-major.
"""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np

MODELS = {
    # key -> (hf_id, query_prompt_name or None, needs_gte_fix)
    "arctic-m": ("Snowflake/snowflake-arctic-embed-m-v2.0", "query", True),
    "qwen3-0.6b": ("Qwen/Qwen3-Embedding-0.6B", "query", False),
    "italian-legal-bert": ("dlicari/Italian-Legal-BERT", None, False),
}


def write_fbin(path, arr):
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    n, dim = arr.shape
    with open(path, "wb") as f:
        f.write(struct.pack("<II", n, dim))
        arr.tofile(f)


def load_model(key, device, max_seq, fp16):
    from sentence_transformers import SentenceTransformer
    hf_id, qprompt, gte_fix = MODELS[key]
    kwargs = dict(trust_remote_code=True, device=device)
    if gte_fix:
        kwargs["config_kwargs"] = {"use_memory_efficient_attention": False,
                                   "unpad_inputs": False}
    if fp16:
        kwargs["model_kwargs"] = {"torch_dtype": "float16"}
    m = SentenceTransformer(hf_id, **kwargs)
    if max_seq:
        m.max_seq_length = max_seq  # bound VRAM/time on the rare very long articles
    return m, qprompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="data/chunks.jsonl")
    ap.add_argument("--model", default="arctic-m", choices=list(MODELS))
    ap.add_argument("--outdir", default="data")
    ap.add_argument("--n-queries", type=int, default=500)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-base", type=int, default=0,
                    help="cap base vectors (0 = all); for quick dry runs")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-seq", type=int, default=2048,
                    help="cap model sequence length (bounds VRAM/time; 0 = model default)")
    ap.add_argument("--fp16", action="store_true", default=True)
    ap.add_argument("--no-fp16", dest="fp16", action="store_false")
    args = ap.parse_args()

    texts, meta = [], []
    with open(args.chunks, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            texts.append(r["text"])
            meta.append({"id": r["id"], "tipo": r["tipo"], "art": r["art"]})
    n_total = len(texts)
    print(f"loaded {n_total} chunks", file=sys.stderr)

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(n_total)
    q_idx = order[: args.n_queries]
    base_idx = order[args.n_queries:]
    if args.max_base:
        base_idx = base_idx[: args.max_base]

    m, qprompt = load_model(args.model, args.device, args.max_seq, args.fp16)
    dim = m.get_embedding_dimension()
    print(f"model={args.model} dim={dim} | base={len(base_idx)} queries={len(q_idx)}",
          file=sys.stderr)

    def encode(ids, as_query):
        sub = [texts[i] for i in ids]
        kw = dict(normalize_embeddings=True, convert_to_numpy=True,
                  batch_size=args.batch, show_progress_bar=True)
        if as_query and qprompt:
            kw["prompt_name"] = qprompt
        t = time.time()
        vecs = m.encode(sub, **kw)
        dt = time.time() - t
        print(f"  encoded {len(sub)} ({'query' if as_query else 'base'}) "
              f"in {dt:.1f}s = {len(sub)/dt:.0f}/s", file=sys.stderr)
        return vecs.astype(np.float32)

    base = encode(base_idx, as_query=False)
    queries = encode(q_idx, as_query=True)

    os.makedirs(args.outdir, exist_ok=True)
    tag = args.model
    write_fbin(f"{args.outdir}/base.{tag}.fbin", base)
    write_fbin(f"{args.outdir}/queries.{tag}.fbin", queries)
    # tipo per base row (int code) for the metadata-filter query benchmark
    tipi = sorted({mt["tipo"] for mt in meta})
    code = {t: i for i, t in enumerate(tipi)}
    base_tipo = np.array([code[meta[i]["tipo"]] for i in base_idx], dtype=np.int32)
    np.save(f"{args.outdir}/base_tipo.{tag}.npy", base_tipo)
    with open(f"{args.outdir}/meta.{tag}.json", "w") as f:
        json.dump({"model": args.model, "hf_id": MODELS[args.model][0], "dim": dim,
                   "n_base": int(len(base_idx)), "n_queries": int(len(q_idx)),
                   "n_tipi": len(tipi), "tipi": tipi, "seed": args.seed}, f, indent=2)
    print(f"wrote base.{tag}.fbin queries.{tag}.fbin base_tipo.{tag}.npy meta.{tag}.json",
          file=sys.stderr)


if __name__ == "__main__":
    main()
