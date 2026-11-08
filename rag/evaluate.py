"""Retrieval + answer evaluation and grid benchmarking."""
import itertools, math, time
import numpy as np
from .config import RAGConfig, PRESETS
from .textutil import norm

METRICS = ["hit", "doc_recall", "complete", "mrr", "ndcg", "ctx_recall", "ctx_precision", "ans_contains"]


def _ndcg(ranked_docs, rel, k):
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked_docs[:k]) if d in rel)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(rel), k)))
    return dcg / ideal if ideal else 0.0


def eval_question(pipe, item, cfg, with_generation=False):
    rel = set(item.get("relevant_docs", []))
    r = pipe.retrieve(item["question"], cfg)
    docs = []
    for h in r["hits"]:
        if h["doc_id"] not in docs:
            docs.append(h["doc_id"])
    hit = float(any(d in rel for d in docs))
    rec = len(rel & set(docs)) / len(rel) if rel else 0.0
    rr = next((1.0 / (i + 1) for i, d in enumerate(docs) if d in rel), 0.0)
    ctx_text = norm(" ".join(c["text"] for c in r["contexts"]))
    ev = item.get("evidence", [])
    ctx_recall = sum(norm(e) in ctx_text for e in ev) / len(ev) if ev else 0.0
    ctx_prec = (sum(c["doc_id"] in rel for c in r["contexts"]) / len(r["contexts"])) if r["contexts"] else 0.0
    m = {"hit": hit, "doc_recall": rec, "complete": float(rec == 1.0), "mrr": rr, "ndcg": _ndcg(docs, rel, cfg.top_k),
         "ctx_recall": ctx_recall, "ctx_precision": ctx_prec,
         "ctx_chars": sum(len(c["text"]) for c in r["contexts"]), "retrieval_ms": r["retrieval_ms"]}
    if with_generation:
        g = pipe.generate(item["question"], r["contexts"], cfg)
        ans = norm(g["answer"])
        golds = item.get("answers", [])
        m["ans_contains"] = float(any(norm(a) in ans for a in golds)) if golds else 0.0
        m["generation_ms"] = g["generation_ms"]
    return m, r


def evaluate(pipe, dataset, cfg, with_generation=False, detail=False):
    cfg = cfg if isinstance(cfg, RAGConfig) else RAGConfig.from_dict(cfg)
    stats = pipe.index_stats(cfg)
    rows, details = [], []
    for item in dataset:
        m, r = eval_question(pipe, item, cfg, with_generation)
        m["type"] = item.get("type", "all")
        rows.append(m)
        if detail:
            details.append({"question": item["question"], "type": m["type"], "metrics": {k: v for k, v in m.items() if k != "type"},
                            "docs": [h["doc_id"] for h in r["hits"]], "relevant": item.get("relevant_docs", [])})
    keys = [k for k in rows[0] if k != "type"] if rows else []
    agg = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    by_type = {}
    for t in sorted({r["type"] for r in rows}):
        sub = [r for r in rows if r["type"] == t]
        by_type[t] = {k: float(np.mean([r[k] for r in sub])) for k in keys}
        by_type[t]["n"] = len(sub)
    out = {"metrics": agg, "by_type": by_type, "index": stats, "n_questions": len(rows)}
    if detail:
        out["details"] = details
    return out


def benchmark(pipe, dataset, base, rag_types, sweep, with_generation=False, progress=None, use_presets=True):
    """Cartesian product of rag_types x sweep values. sweep: {param: [values]}."""
    base = base if isinstance(base, dict) else base.to_dict()
    keys = list(sweep)
    combos = list(itertools.product(*[sweep[k] for k in keys])) if keys else [()]
    jobs = [(rt, dict(zip(keys, c))) for rt in rag_types for c in combos]
    rows = []
    for i, (rt, over) in enumerate(jobs):
        d = {**base, **(PRESETS.get(rt, {}) if use_presets else {}), "rag_type": rt, **over}
        cfg = RAGConfig.from_dict(d)
        try:
            res = evaluate(pipe, dataset, cfg, with_generation)
            rows.append({"rag_type": rt, "overrides": over, "config": cfg.to_dict(), **res})
        except Exception as e:
            rows.append({"rag_type": rt, "overrides": over, "config": cfg.to_dict(), "error": str(e)})
        if progress:
            progress(i + 1, len(jobs))
    return rows
