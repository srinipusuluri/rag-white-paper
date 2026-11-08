"""Headless experiments for the paper. Usage: .venv/bin/python scripts/run_experiments.py
Writes results/experiments.json with per-question metrics for every configuration (for bootstrap CIs)."""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rag.config import RAGConfig, PRESETS
from rag.pipeline import RAGPipeline
from rag.evaluate import eval_question

docs = {p.name: p.read_text() for p in sorted((ROOT / "data" / "sample").glob("*.md"))}
data = json.loads((ROOT / "data" / "sample_eval.json").read_text())
pipe = RAGPipeline(max_bundles=4)
pipe.set_docs(docs)

BGE = "st:BAAI/bge-small-en-v1.5"
MINI = "st:all-MiniLM-L6-v2"
CE = "ce:cross-encoder/ms-marco-MiniLM-L-6-v2"
OUT = {"n_docs": len(docs), "n_questions": len(data), "experiments": {}}


def run(exp, name, **over):
    d = {**PRESETS.get(over.get("rag_type", "hybrid"), {}), **over}
    cfg = RAGConfig.from_dict(d)
    stats = pipe.index_stats(cfg)
    rows = []
    for it in data:
        m, _ = eval_question(pipe, it, cfg)
        m["type"] = it["type"]
        rows.append(m)
    OUT["experiments"].setdefault(exp, []).append({"name": name, "overrides": over, "index": stats, "rows": rows})
    mean = lambda k: sum(r[k] for r in rows) / len(rows)
    print(f"[{exp}] {name:40s} hit={mean('hit'):.2f} complete={mean('complete'):.2f} mrr={mean('mrr'):.2f} "
          f"ctxrec={mean('ctx_recall'):.2f} ms={mean('retrieval_ms'):.1f}", flush=True)


# E1: architectures x embedders
for emb in ["tfidf_lsa", MINI, BGE]:
    for rt in ["naive", "sparse", "hybrid", "hybrid_rerank", "graph", "advanced"]:
        run("E1_arch", f"{rt}|{emb}", rag_type=rt, embed_model=emb)
# E1b: cross-encoder reranker
for emb in [BGE]:
    run("E1_arch", f"hybrid_rerank_ce|{emb}", rag_type="hybrid_rerank", embed_model=emb, reranker=CE)
    run("E1_arch", f"advanced_ce|{emb}", rag_type="advanced", embed_model=emb, reranker=CE)

# E2: chunk size / strategy (hybrid + BGE)
for cs in [100, 200, 400, 800, 1600]:
    run("E2_chunk_size", f"chunk_size={cs}", rag_type="hybrid", embed_model=BGE, chunk_size=cs, chunk_overlap=min(50, cs // 4))
for ov in [0, 25, 50, 100]:
    run("E2_overlap", f"overlap={ov}", rag_type="hybrid", embed_model=BGE, chunk_size=400, chunk_overlap=ov)
for st in ["fixed", "recursive", "sentence", "semantic", "parent_child"]:
    run("E2_strategy", f"strategy={st}", rag_type="hybrid", embed_model=BGE, chunk_strategy=st)

# E3: top_k and candidate pool (hybrid_rerank + BGE)
for k in [1, 2, 4, 8, 12]:
    run("E3_topk", f"top_k={k}", rag_type="hybrid_rerank", embed_model=BGE, top_k=k)
for ck in [5, 10, 20, 50, 100]:
    run("E3_pool", f"candidate_k={ck}", rag_type="hybrid_rerank", embed_model=BGE, candidate_k=ck)

# E4: fusion
for k in [1, 10, 60, 200]:
    run("E4_rrfk", f"rrf_k={k}", rag_type="hybrid", embed_model=BGE, fusion="rrf", rrf_k=k)
for a in [0.0, 0.25, 0.5, 0.75, 1.0]:
    run("E4_alpha", f"alpha={a}", rag_type="hybrid", embed_model=BGE, fusion="weighted", hybrid_alpha=a)

# E5: BM25 k1 x b (sparse only)
for k1 in [0.6, 1.2, 1.5, 2.0, 3.0]:
    for b in [0.0, 0.25, 0.5, 0.75, 1.0]:
        run("E5_bm25", f"k1={k1},b={b}", rag_type="sparse", bm25_k1=k1, bm25_b=b)

# E6: advanced-pipeline ablations (BGE)
base = dict(rag_type="advanced", embed_model=BGE)
for name, ov in [("no query transform", dict(query_transform="none")), ("hyde", dict(query_transform="hyde")),
                 ("decompose", dict(query_transform="decompose")), ("no rerank", dict(advanced_rerank=False)),
                 ("no graph", dict(advanced_graph=False)), ("no mmr", dict(use_mmr=False)),
                 ("no ctx window", dict(context_window=0)), ("compress", dict(compress=True))]:
    run("E6_adv", name, **{**PRESETS["advanced"], **base, **ov})
run("E6_adv", "full pipeline",**{**PRESETS["advanced"], **base})

# E7: graph hyperparameters
for h in [0, 1, 2, 3]:
    run("E7_graph_hops", f"hops={h}", rag_type="graph", embed_model=BGE, graph_hops=h)
for p in [0.0, 1.0, 2.0, 3.0]:
    run("E7_graph_idf", f"idf_power={p}", rag_type="graph", embed_model=BGE, graph_idf_power=p)

(ROOT / "results" / "experiments.json").write_text(json.dumps(OUT))
print("saved")
