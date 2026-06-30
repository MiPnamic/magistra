# Risultati: indice normativo (recall)

Embedding reali (arctic-m, 768-dim, L2-normalizzati) del corpus normativo italiano.
Ground truth: KNN esatto (forza bruta su GPU). Operating point fisso:
nprobes=32, ef=128, refine_factor=16 (RaBitQ). Ogni run e' un processo
isolato. recall@k e' overlap con il KNN esatto, NON rilevanza di retrieval.

| motore/variante | N | esito | recall@10 | recall@100 | recall@10 filtr | build ms | query p95 ms | query filtrata p95 ms | disco MB | peak RSS MB | wall s |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lancedb/ivf_hnsw_flat | 100,000 | ok | 0.9496 | 0.9056 | 0.6606 | 5737 | 5.94 | 14.12 | 595.3 | 2497 | 15 |
| lancedb/ivf_hnsw_sq | 100,000 | ok | 0.9348 | 0.8985 | 0.6573 | 5104 | 4.77 | 15.33 | 375.7 | 2047 | 13 |
| lancedb/ivf_rq | 100,000 | ok | 0.9496 | 0.9113 | 0.34 | 2677 | 11.34 | 6.12 | 304.3 | 2322 | 13 |
| usearch/hnsw_flat_f32 | 100,000 | ok | 0.9644 | 0.9489 | n/d | 14090 | 1.25 | n/d | 307.1 | 661 | 15 |
| duckdb/vss_hnsw | 100,000 | ok | 0.9598 | 0.9485 | 0.0699 | 24639 | 26.83 | 49.41 | 765.0 | 2205 | 60 |
| lancedb/ivf_hnsw_flat | 250,000 | ok | 0.9456 | 0.9142 | 0.5538 | 20345 | 9.45 | 30.2 | 1490.8 | 5236 | 39 |
| lancedb/ivf_hnsw_sq | 250,000 | ok | 0.9292 | 0.9028 | 0.5366 | 10249 | 8.56 | 29.8 | 939.8 | 4778 | 28 |
| lancedb/ivf_rq | 250,000 | ok | 0.9496 | 0.9173 | 0.2923 | 5555 | 12.7 | 9.33 | 759.9 | 4640 | 22 |
| usearch/hnsw_flat_f32 | 250,000 | ok | 0.9608 | 0.9405 | n/d | 50465 | 1.46 | n/d | 767.8 | 1576 | 52 |
| duckdb/vss_hnsw | 250,000 | ok | 0.9532 | 0.9346 | 0.0537 | 65528 | 26.51 | 43.69 | 1931.5 | 4708 | 107 |
| lancedb/ivf_hnsw_flat | 500,000 | ok | 0.9382 | 0.8897 | 0.4831 | 54448 | 16.05 | 30.07 | 2980.4 | 5394 | 89 |
| lancedb/ivf_hnsw_sq | 500,000 | ok | 0.94 | 0.8943 | 0.5096 | 14281 | 10.47 | 50.59 | 1878.3 | 5472 | 42 |
| lancedb/ivf_rq | 500,000 | ok | 0.9466 | 0.9089 | 0.2355 | 9670 | 12.45 | 11.39 | 1519.0 | 5222 | 41 |
| usearch/hnsw_flat_f32 | 500,000 | ok | 0.948 | 0.9293 | n/d | 112687 | 1.58 | n/d | 1535.6 | 3102 | 115 |
| duckdb/vss_hnsw | 500,000 | ok | 0.9414 | 0.924 | 0.0487 | 145501 | 37.89 | 48.39 | 3862.8 | 8262 | 212 |
| lancedb/ivf_hnsw_flat | 667,736 | ok | 0.9518 | 0.9026 | 0.4768 | 50447 | 82.56 | 67.52 | 3980.2 | 6285 | 114 |
| lancedb/ivf_hnsw_sq | 667,736 | ok | 0.926 | 0.8861 | 0.4846 | 23708 | 15.77 | 63.32 | 2507.6 | 7118 | 66 |
| lancedb/ivf_rq | 667,736 | ok | 0.9574 | 0.9174 | 0.2359 | 10788 | 13.83 | 15.09 | 2028.4 | 7111 | 47 |
| usearch/hnsw_flat_f32 | 667,736 | ok | 0.9212 | 0.909 | n/d | 158309 | 1.34 | n/d | 2050.8 | 4143 | 161 |
| duckdb/vss_hnsw | 667,736 | ok | 0.9268 | 0.9111 | 0.0467 | 179845 | 27.06 | 45.95 | 5176.5 | 10558 | 245 |

_recall@10 filtr e' la recall sotto filtro per tipo atto, contro il KNN esatto nel
sottoinsieme filtrato: distingue il prefilter (recall tiene) dal postfilter (crolla).
USearch e' HNSW puro senza prefilter su metadato: colonna filtrata n/d per natura._
