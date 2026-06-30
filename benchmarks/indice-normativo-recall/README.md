# Benchmark: recall dell'indice normativo

Questo benchmark e' il seguito diretto di [indice-normativo-scala](../indice-normativo-scala/).
Quello misurava la **scala** (build, latenza, disco) con vettori sintetici e
chiudeva con una riga esplicita: _"la recall e' un'altra domanda, va fatta con
dati veri, e qui non c'e'"_. Questo la misura, su embedding reali del corpus
normativo italiano. Alimenta la discussione su [#13](https://github.com/Italian-Builders-Org/magistra/issues/13),
[#15](https://github.com/Italian-Builders-Org/magistra/issues/15) e
[#16](https://github.com/Italian-Builders-Org/magistra/issues/16).

## La domanda

Una misura che squalifica (round-1: PGlite fuori dall'indice, per tempi di build)
non autorizza la scelta del sostituto senza misurarne l'asse che conta. Per un
indice normativo quell'asse e' la **recall**: in ambito legale un richiamo mancato
e' un danno, non un fastidio. La domanda di round-2 e': fra i motori embedded
nativi che reggono la scala, quale recupera gli stessi vicini della ricerca esatta,
e a quale costo di build, latenza e disco?

## I due recall, da non confondere

- **Recall del modello** (qualita' dell'embedder): l'articolo giusto sta vicino
  alla query nello spazio degli embedding? Dipende dal modello, non dal motore.
  E' la domanda di [JuriFindIT](#fonti) e del thread #16. Qui **non** si misura.
- **Recall dell'indice** (fedelta' del motore ANN): l'indice approssimato
  restituisce gli stessi vicini del KNN esatto a forza bruta? Dipende dal motore,
  non dal modello. E' la domanda di questo benchmark.

I due piani sono indipendenti. Qui si fissa **un** embedder (lo stesso per tutti i
motori) e si misura solo quanto ogni indice si avvicina all'esatto.

## Cosa misura

Su una fetta di N embedding reali del corpus, per ogni motore:

- **recall@10** e **recall@100**: overlap fra i vicini dell'indice e quelli del
  KNN esatto (forza bruta su GPU). Ground truth calcolata, non etichettata: niente
  query annotate, niente JuriFindIT, niente LLM. Auto-supervisionata dai vettori.
- **build**, **latenza p95** (semplice e filtrata per metadato), **disco**, **peak RSS**.

Motori sotto esame, tutti embedded nativi su disco:

| variante | indice | note |
|---|---|---|
| `ivf_hnsw_flat` | LanceDB IVF_HNSW, piena precisione | **il candidato**; corregge il mismatch di famiglia di round-1 (li' il controllo era IVF_PQ) |
| `ivf_hnsw_sq` | LanceDB IVF_HNSW + scalar quant 8-bit | la via di mezzo di produzione |
| `ivf_rq` | LanceDB IVF + RaBitQ 1-bit + rerank | la quantizzazione aggressiva |
| `hnsw_flat_f32` | USearch HNSW puro, f32 | controllo a implementazione indipendente |

USearch non ha prefilter su metadato: la colonna filtrata e' `n/d` per natura. Nel
dominio legale il filtro (vigenza, tipo atto) e' la norma, e metterlo accanto a
LanceDB e' parte del punto.

## L'embedder

Si usa **[snowflake-arctic-embed-m-v2.0](https://huggingface.co/Snowflake/snowflake-arctic-embed-m-v2.0)**
(305M, 768-dim, Apache-2.0, open-weight, eseguibile in locale): scelta motivata
dall'evidenza di JuriFindIT per il retrieval normativo in italiano, non da
reputazione. Open-weight e' un requisito, non una preferenza: un progetto OSS non
puo' dipendere da API a pagamento per produrre gli embedding. Il confronto fra
embedder (arctic-m vs Qwen3-Embedding-0.6B vs Italian-Legal-BERT) e' un lavoro
separato per #16: e' recall del modello, non dell'indice.

## Il corpus

[italia-corpus](https://github.com/ahmeabd/italia-corpus) (tutta la legislazione
statale da Normattiva come Markdown, CC-BY), troncato per articolo. ~668k articoli
reali. Si campiona deterministicamente, si tengono da parte 500 articoli come query
(esclusi dalla base), e lo sweep prende le prime N righe come base.

**Nota di qualita' del dato, rilevante per l'ingest di Magistra**: il Codice Penale
e il Codice Civile sono *testi annessi* ai rispettivi regi decreti del 1930. Gli
scraper che camminano gli atti per provvedimento di emanazione prendono il decreto
e **mancano il corpo del codice**. Nel corpus, il file del Codice Penale contiene
solo i 3 articoli del decreto di approvazione, non i ~730 articoli sostanziali.
Magistra incontrera' lo stesso muro partendo dal Codice Penale: il corpo va preso
dall'export Akoma Ntoso di Normattiva del testo annesso, non dal corpus derivato.

## Come eseguire

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python sentence-transformers "transformers==4.49.0" lancedb usearch pyarrow einops

# 1. corpus -> articoli
.venv/bin/python src/chunk.py --corpus data/italia-corpus --out data/chunks.jsonl
# 2. articoli -> embedding reali (precompute, fuori dalla misura)
.venv/bin/python src/embed.py --model arctic-m --batch 128 --max-seq 512
# 3. sweep (ground truth esatta + tutti i motori, processi isolati)
.venv/bin/python src/run.py     # RECALL_N=100000,250000,500000 di default
```

Risultati in `REPORT.md` e `results.json`, riscritti dopo ogni run.

## Risultati

Embedding reali arctic-m (768-dim) di tutta la legislazione statale italiana,
cinque motori. Operating point fisso (nprobes=32, ef=128, refine_factor=16); la
tabella completa per ogni N e' in [REPORT.md](REPORT.md). Qui a 500k (oltre la
scala MVP; il corpus pieno a 667k ripete lo stesso quadro):

| motore | recall@10 | recall@100 | recall@10 filtr* | build | query p95 | filtr p95 | disco | peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LanceDB IVF_HNSW_FLAT | 0,938 | 0,890 | 0,48 | 54 s | 16 ms | 30 ms | 2980 MB | 5,4 GB |
| LanceDB IVF_HNSW_SQ | 0,940 | 0,894 | 0,51 | 14 s | 10 ms | 51 ms | 1878 MB | 5,5 GB |
| LanceDB IVF_RQ (RaBitQ) | 0,947 | 0,909 | 0,24 | 10 s | 12 ms | 11 ms | 1519 MB | 5,2 GB |
| USearch HNSW f32 | 0,948 | 0,929 | n/d | 113 s | 1,6 ms | n/d | 1536 MB | 3,1 GB |
| DuckDB VSS (HNSW) | 0,941 | 0,924 | 0,05 | 146 s | 38 ms | 48 ms | 3863 MB | 8,3 GB |

*recall@10 sotto filtro per tipo atto, a nprobes/ef di base (il pavimento): e'
recuperabile, ma solo da chi prefiltra. Vedi sotto.

## Lettura

Quattro cose, e il filtro le riordina tutte.

1. **Senza filtro, la recall non separa i motori.** Ogni motore, ogni scala,
   recall@10 a 0,94 piu' o meno 0,02. L'asse su cui pensavo si sarebbe decisa la
   scelta e' piatto. Serviva a escludere un crollo, e il crollo non c'e'.
2. **Senza filtro, RaBitQ pareggia la piena precisione.** Con rerank, RaBitQ
   pareggia il recall@10 e batte il recall@100 della piena precisione, a un terzo
   del tempo di build e meta' disco. La mia cautela di round-1 sulla quantizzazione
   "lossy" era sbagliata, su query non filtrate.
3. **Ma il dominio legale filtra (vigenza, tipo atto), e il filtro decide.** Sotto
   filtro per tipo, la differenza fra i motori non e' piu' un delta, e' un muro.
   - **DuckDB postfiltra.** Il suo core ANN e' usearch (le query non filtrate lo
     dicono: 0,94 e ~1,9 ms, come USearch). Ma applica il WHERE dopo il top-k HNSW:
     la recall@10 filtrata crolla a 0,05 e non si recupera nemmeno alzando ef_search
     di 64 volte (a 8192 resta 0,07, la latenza va a 100 ms). Sull'asse per cui lo
     si proponeva, non regge.
   - **LanceDB prefiltra.** Stessa query, recall@10 filtrata recuperabile alzando
     nprobes: la piena precisione arriva a 0,99 (a costo di latenza, ~90 ms a tutti
     i probe), RaBitQ si ferma a ~0,80 ma resta economico (~15 ms). Prefilter
     recuperabile contro postfilter no: e' questa la differenza architetturale.
   - **USearch non filtra affatto**, nativamente. Ottimo per un percorso veloce
     senza filtro, fuori gioco per quello filtrato.
4. **Quindi la scelta e' LanceDB, e dentro LanceDB e' un tradeoff.** E' l'unico che
   prefiltra e ha il filtro. La variante non e' "RaBitQ e basta" come avevo scritto
   prima di misurare il filtrato: RaBitQ vince su build, disco e recall non
   filtrata, ma sul filtrato la piena precisione arriva piu' in alto (0,99 contro
   0,80). Flat se la recall filtrata e' prioritaria, RaBitQ se il suo tetto a ~0,80
   basta e conta l'efficienza. Il tuning di nprobes a un target di recall filtrata
   resta di Magistra.

## Limiti

- **Query = articoli held-out, non domande.** La recall dell'indice e' ben
  definita con qualunque distribuzione di query nello stesso spazio; usare articoli
  reali tenuti fuori dalla base e' label-free e riproducibile. Ma query e base
  vengono dalla stessa distribuzione (caso simmetrico): la recall assoluta e' quindi
  un limite superiore rispetto a query-domanda reali (distribuzione asimmetrica).
  Il **ranking fra motori**, che e' cio' che usiamo per decidere, e' robusto a
  questo. Un set di query-domanda e' lavoro per #16.
- **Troncamento a 512 token.** arctic-m regge 8192, ma per i tempi di embedding
  l'articolo e' troncato a 512 token. Per la distribuzione dei vettori (l'oggetto
  della misura) e' irrilevante; per la recall del modello no, ed e' un'altra ragione
  per cui quel confronto e' separato.
- **Operating point fisso** (nprobes, ef, refine_factor uguali nello sweep): la
  recall e' regolabile alzandoli a costo di latenza. Il punto e' il confronto a
  parita' di sforzo, non il massimo per ogni motore.
- **Un solo embedder.** Misura l'indice, non il modello.

## Cosa non conclude

Non sceglie l'embedder (recall del modello, #16). Misura solo quanto ogni indice
e' fedele all'esatto su vettori legali reali, e a quale costo. Da' il dato che a
round-1 mancava per ratificare il motore sostitutivo, separando cio' che e' stato
dimostrato (PGlite fuori) da cio' che andava ancora misurato (quale motore dentro).

## Fonti

- JuriFindIT: Dalla Noce et al., _Statutory Article Retrieval for Italian Law_,
  Findings of EACL 2026. Primo dataset di retrieval di articoli normativi per il
  diritto italiano. Citato come evidenza per la scelta dell'embedder; il dataset
  non e' (ancora) rilasciato pubblicamente, quindi qui se ne segue il **metodo**,
  non i dati.
