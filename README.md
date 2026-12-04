# RAG White Paper & RAG Lab

Companion repository for the technical paper **"Retrieval-Augmented Generation: A Survey of Techniques and a Practical
Guide to Hyperparameter Tuning"**, plus **RAG Lab**, the framework used to run the comparisons.

## Contents
| Path | What |
|---|---|
| [`paper/rag_tuning.pdf`](paper/rag_tuning.pdf) | The paper (PDF). LaTeX sources are alongside (`rag_tuning.tex`, `tables*.tex`). |
| `rag/`, `server.py`, `static/` | RAG Lab: pipelines, FastAPI server and browser UI |
| `data/` | Sample corpus (hand-written docs + generated distractors) and evaluation set |
| `scripts/` | Distractor-document generator |
| `results/` | Saved benchmark outputs (JSON) |

Build the paper: `cd paper && pdflatex rag_tuning.tex` (run twice).

## RAG types compared
Naive (dense), sparse (BM25), hybrid (dense+BM25 with RRF/weighted fusion), hybrid + re-ranking, graph RAG
(entity graph + personalised PageRank), and advanced (query rewriting, graph fusion, re-ranking, MMR, context expansion).
The UI exposes every hyper-parameter (chunking, embedding model, fusion, re-ranker, graph, generation) and a built-in
Glossary tab explains the terminology.

---

# RAG Lab

Configurable RAG research framework with a browser UI for every hyper-parameter, built to produce
comparison tables (naive / sparse / hybrid / hybrid+rerank / graph / advanced) for a technical paper.

## Run
```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python server.py        # http://127.0.0.1:8000
```
Optional: `pip install sentence-transformers` for `st:*` embeddings and `ce:*` cross-encoder re-rankers.
API back-ends: set `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`, or run Ollama locally.

## What you can control (all generated from `rag/config.py` SCHEMA)
| Group | Knobs |
|---|---|
| Chunking | strategy (fixed, recursive, sentence, semantic, parent_child), size, overlap, parent size, semantic threshold |
| Embedding | hashing, tfidf_lsa, `st:<any sentence-transformers id>`, `openai:<model>`, `ollama:<model>`, dimension |
| Retrieval | top-k, candidate pool, BM25 k1/b, fusion (RRF / weighted), alpha, RRF k |
| Re-ranking | lexical (offline), `ce:<cross-encoder>`, LLM scoring |
| Graph | hops, seed chunks, PageRank damping, rare-entity (idf) power, graph weight |
| Advanced | query transform (multi-query, HyDE, decompose), # variants, rerank, graph fusion, MMR λ, context window, compression |
| Generation | extractive / Anthropic / OpenAI / Ollama, model, temperature, max tokens, system prompt |

## Workflow for the paper
1. **Corpus & Eval set** tab: load the sample (16 hand-written docs + ~108 generated look-alike distractors,
   18 questions: keyword / semantic / multi-hop) or upload your own docs and an eval JSON.
2. **Playground**: inspect a query; "Compare all 6" shows each architecture's contexts, scores and pipeline trace.
3. **Benchmark**: pick RAG types + sweep any parameters (e.g. chunk_size 200,400,800 × embed_model).
4. Export a full Markdown report, LaTeX (booktabs) table, CSV or raw JSON. Raw results also land in `results/`.

## Metrics
Hit@k, DocRec, Complete (all gold docs retrieved - the multi-hop metric), MRR, nDCG, **CtxRec** (gold evidence
strings present in the final context; independent of chunking), CtxPrec, AnsAcc (generation), context size,
retrieval latency, index build time. Per-question-type breakdown included.

## Caveats (read before citing numbers)
- The sample set is tiny (18 questions) and synthetic; the graph defaults were tuned on it. Use it to validate the
  framework, then evaluate on your own corpus (and larger sets) for publishable claims. Report confidence intervals.
- Offline fallbacks: without an LLM, multi-query/HyDE/decompose use heuristics (HyDE = pseudo-relevance feedback), and
  the extractive generator just selects overlapping sentences, so AnsAcc is only meaningful with a real LLM.
- `tfidf_lsa` / `hashing` are lexical-ish; paraphrase (semantic) questions need neural embeddings (`st:*`).
- Graph entities come from a capitalisation heuristic, not an NER/LLM extractor; there are no community summaries
  (this is GraphRAG-style *local* search via personalised PageRank, not the full Microsoft GraphRAG).
- Latencies are single warm runs on one machine; repeat for stable timings.

---

## 📬 Connect with me

Suggestions, questions or job opportunities? Reach me on LinkedIn: **[Srinivasa Pusuluri](https://www.linkedin.com/in/pusulurisrinivasa/)**
