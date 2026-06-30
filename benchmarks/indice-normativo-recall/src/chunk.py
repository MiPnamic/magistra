#!/usr/bin/env python3
"""Chunk the Italian-legislation Markdown corpus into per-article records.

Input: a directory tree of .md files (italia-corpus layout), each file one act
with a YAML-ish frontmatter block and a body whose articles are delimited by
Markdown headers like `## Art. 575.` / `## Art. 575-bis.`.

Output: chunks.jsonl, one JSON object per article:
  {id, urn, tipo, art, file, n_chars, text}

The statutory article is the natural retrieval unit (it is also JuriFindIT's
granularity), so we chunk per article, not per fixed token window. arctic-m
handles 8192 tokens, so the overwhelming majority of articles fit whole; we log
how many exceed a soft character ceiling instead of silently splitting them.

This measures the engine, so the only thing that matters about the text is that
it is REAL legal prose with a realistic embedding distribution. We still clean
Markdown links to plain label text so the embedder sees statute, not URLs.
"""
import argparse
import json
import os
import re
import sys

FM_DELIM = "---"
ART_RE = re.compile(r"^#{1,6}\s*Art(?:icolo)?\.?\s*", re.IGNORECASE)
# Capture the article designation token after the header, e.g. "575", "575-bis".
ART_NUM_RE = re.compile(r"^#{1,6}\s*Art(?:icolo)?\.?\s*([0-9]+(?:[-\s]?(?:bis|ter|quater|quinquies|sexies|septies|octies|novies|decies))*)", re.IGNORECASE)
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")  # [label](url) -> label
WS_RE = re.compile(r"[ \t]+")
MULTINL_RE = re.compile(r"\n{3,}")


def parse_frontmatter(text):
    """Return (meta_dict, body) splitting a leading --- ... --- block."""
    if not text.startswith(FM_DELIM):
        return {}, text
    end = text.find("\n" + FM_DELIM, len(FM_DELIM))
    if end == -1:
        return {}, text
    block = text[len(FM_DELIM):end].strip("\n")
    body = text[end + 1 + len(FM_DELIM):]
    meta = {}
    for line in block.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        v = v.strip().strip('"').strip("'")
        meta[k.strip()] = v
    return meta, body.lstrip("\n")


def clean(text):
    text = MD_LINK_RE.sub(r"\1", text)
    text = WS_RE.sub(" ", text)
    text = MULTINL_RE.sub("\n\n", text)
    return text.strip()


def split_articles(body):
    """Yield (art_token, article_text). Falls back to one chunk if no Art headers."""
    lines = body.splitlines()
    idxs = [i for i, ln in enumerate(lines) if ART_RE.match(ln)]
    if not idxs:
        return
    for j, start in enumerate(idxs):
        end = idxs[j + 1] if j + 1 < len(idxs) else len(lines)
        header = lines[start]
        m = ART_NUM_RE.match(header)
        art = m.group(1).replace(" ", "").lower() if m else str(j + 1)
        chunk = "\n".join(lines[start:end])
        yield art, chunk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="root dir of the .md corpus")
    ap.add_argument("--out", default="data/chunks.jsonl")
    ap.add_argument("--min-chars", type=int, default=80,
                    help="drop articles shorter than this (headers, stubs)")
    ap.add_argument("--soft-max-chars", type=int, default=12000,
                    help="log articles longer than this (~3k tokens); not split")
    ap.add_argument("--include", nargs="*", default=None,
                    help="only files whose path contains one of these substrings")
    args = ap.parse_args()

    files = []
    for root, _, names in os.walk(args.corpus):
        for n in names:
            if n.endswith(".md") and n.upper() not in ("README.MD", "CONTRIBUTING.MD"):
                p = os.path.join(root, n)
                if args.include and not any(s in p for s in args.include):
                    continue
                files.append(p)
    files.sort()

    n_chunks = 0
    n_files_with_arts = 0
    n_long = 0
    n_short_dropped = 0
    tipi = {}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as out:
        for p in files:
            try:
                raw = open(p, encoding="utf-8").read()
            except Exception as e:
                print(f"skip {p}: {e}", file=sys.stderr)
                continue
            meta, body = parse_frontmatter(raw)
            tipo = meta.get("tipo", "?")
            urn = meta.get("urn", "")
            vigente = meta.get("vigente", "")
            had = False
            for art, chunk in split_articles(body):
                txt = clean(chunk)
                if len(txt) < args.min_chars:
                    n_short_dropped += 1
                    continue
                if len(txt) > args.soft_max_chars:
                    n_long += 1
                had = True
                rec = {
                    "id": n_chunks,
                    "urn": urn,
                    "tipo": tipo,
                    "vigente": vigente,
                    "art": art,
                    "file": os.path.relpath(p, args.corpus),
                    "n_chars": len(txt),
                    "text": txt,
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_chunks += 1
                tipi[tipo] = tipi.get(tipo, 0) + 1
            if had:
                n_files_with_arts += 1

    print(f"files scanned:        {len(files)}", file=sys.stderr)
    print(f"files with articles:  {n_files_with_arts}", file=sys.stderr)
    print(f"chunks written:       {n_chunks}  -> {args.out}", file=sys.stderr)
    print(f"short dropped:        {n_short_dropped}", file=sys.stderr)
    print(f"long (> {args.soft_max_chars} ch): {n_long}", file=sys.stderr)
    top = sorted(tipi.items(), key=lambda kv: -kv[1])[:12]
    print("tipo distribution (top):", file=sys.stderr)
    for k, v in top:
        print(f"  {v:>8}  {k}", file=sys.stderr)


if __name__ == "__main__":
    main()
