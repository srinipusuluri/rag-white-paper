"""Turn benchmark rows into paper-ready Markdown / LaTeX / CSV."""
import csv, io, datetime

PROS_CONS = {
    "naive": ("Naive (dense)",
              "Simplest; lowest latency and index cost; easy to debug.",
              "Misses exact identifiers / rare terms; quality bounded by embedding + chunk size; no multi-hop; redundant chunks."),
    "sparse": ("Sparse (BM25)",
               "Exact term matching (IDs, codes, names); no embedding model; interpretable; cheap.",
               "Vocabulary mismatch with paraphrased queries; no semantics; sensitive to tokenisation."),
    "hybrid": ("Hybrid (dense+BM25)",
               "Robust across keyword and semantic queries; fusion is cheap (RRF needs no tuning).",
               "Two indexes to maintain; fusion hyper-parameters; still single-hop."),
    "hybrid_rerank": ("Hybrid + re-rank",
                      "Higher precision@k and MRR by re-scoring a wide candidate pool.",
                      "Extra latency/cost per query; bounded by first-stage candidate recall."),
    "graph": ("Graph RAG",
              "Connects facts across documents via shared entities -> multi-hop questions; explainable paths.",
              "Costly index build (entity extraction); brittle to extraction errors; hub entities add noise; updates are expensive."),
    "advanced": ("Advanced (rewrite+MMR+expand)",
                 "Query rewriting raises recall; MMR adds diversity; window expansion and compression tune context.",
                 "Many interacting hyper-parameters; multiplied latency/LLM calls; harder to attribute gains; error compounding."),
}

MAIN = [("hit", "Hit@k"), ("doc_recall", "DocRec"), ("complete", "Complete"), ("mrr", "MRR"), ("ndcg", "nDCG"),
        ("ctx_recall", "CtxRec"), ("ctx_precision", "CtxPrec"), ("ans_contains", "AnsAcc")]


def label(r):
    o = ", ".join(f"{k}={v}" for k, v in r.get("overrides", {}).items())
    return r["rag_type"] + (f" ({o})" if o else "")


def _ok(rows):
    return [r for r in rows if "metrics" in r]


def _cols(rows):
    have = set()
    for r in _ok(rows):
        have |= set(r["metrics"])
    return [(k, n) for k, n in MAIN if k in have]


def to_csv(rows):
    cols = _cols(rows)
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["method", "rag_type", "overrides"] + [k for k, _ in cols] +
               ["ctx_chars", "retrieval_ms", "n_chunks", "index_ms", "graph_ms"])
    for r in _ok(rows):
        m, ix = r["metrics"], r["index"]
        w.writerow([label(r), r["rag_type"], r.get("overrides", {})] + [round(m.get(k, 0), 4) for k, _ in cols] +
                   [round(m.get("ctx_chars", 0)), round(m.get("retrieval_ms", 0), 2), ix["n_chunks"], ix["index_ms"], ix["graph_ms"]])
    return out.getvalue()


def to_markdown_table(rows):
    cols = _cols(rows)
    ok = _ok(rows)
    best = {k: max((r["metrics"].get(k, 0) for r in ok), default=0) for k, _ in cols}
    h = "| Method | " + " | ".join(n for _, n in cols) + " | Ctx chars | Retr. ms | Index ms |\n"
    h += "|" + "---|" * (len(cols) + 4) + "\n"
    for r in ok:
        m = r["metrics"]
        cells = []
        for k, _ in cols:
            v = m.get(k, 0)
            cells.append(f"**{v:.3f}**" if v == best[k] and v > 0 else f"{v:.3f}")
        h += f"| {label(r)} | " + " | ".join(cells) + f" | {m.get('ctx_chars', 0):.0f} | {m.get('retrieval_ms', 0):.1f} | {r['index']['index_ms']:.0f} |\n"
    return h


def to_latex(rows, caption="Retrieval quality and cost by RAG architecture.", lab="tab:rag-results"):
    cols = _cols(rows)
    ok = _ok(rows)
    best = {k: max((r["metrics"].get(k, 0) for r in ok), default=0) for k, _ in cols}
    esc = lambda s: s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
    t = "\\begin{table}[t]\n\\centering\n\\small\n\\begin{tabular}{l" + "r" * (len(cols) + 2) + "}\n\\toprule\n"
    t += "Method & " + " & ".join(n for _, n in cols) + " & Ctx & ms \\\\\n\\midrule\n"
    for r in ok:
        m = r["metrics"]
        cells = []
        for k, _ in cols:
            v = m.get(k, 0)
            cells.append(f"\\textbf{{{v:.3f}}}" if v == best[k] and v > 0 else f"{v:.3f}")
        t += f"{esc(label(r))} & " + " & ".join(cells) + f" & {m.get('ctx_chars', 0):.0f} & {m.get('retrieval_ms', 0):.1f} \\\\\n"
    t += f"\\bottomrule\n\\end{{tabular}}\n\\caption{{{caption}}}\n\\label{{{lab}}}\n\\end{{table}}\n"
    return t


def by_type_markdown(rows, metric="ctx_recall"):
    ok = _ok(rows)
    types = sorted({t for r in ok for t in r["by_type"]})
    if not types:
        return ""
    s = f"| Method | " + " | ".join(f"{t} (n={next((r['by_type'][t]['n'] for r in ok if t in r['by_type']), 0)})" for t in types) + " |\n"
    s += "|" + "---|" * (len(types) + 1) + "\n"
    for r in ok:
        s += f"| {label(r)} | " + " | ".join(f"{r['by_type'].get(t, {}).get(metric, 0):.3f}" for t in types) + " |\n"
    return s


def findings(rows):
    ok = _ok(rows)
    if not ok:
        return ""
    out = []
    for k, n in (("ctx_recall", "context recall"), ("mrr", "MRR"), ("complete", "complete multi-doc retrieval")):
        if all(k in r["metrics"] for r in ok):
            b = max(ok, key=lambda r: r["metrics"][k])
            out.append(f"- Best {n}: **{label(b)}** ({b['metrics'][k]:.3f}).")
    fast = min(ok, key=lambda r: r["metrics"]["retrieval_ms"])
    out.append(f"- Lowest retrieval latency: **{label(fast)}** ({fast['metrics']['retrieval_ms']:.1f} ms).")
    types = sorted({t for r in ok for t in r["by_type"]})
    for t in types:
        vals = [r["by_type"].get(t, {}).get("ctx_recall", -1) for r in ok]
        top = max(vals)
        winners = [r for r, v in zip(ok, vals) if v == top]
        if len(winners) > 1:
            out.append(f"- Context recall on *{t}* questions: {len(winners)} methods tie at {top:.3f}.")
        else:
            out.append(f"- Best context recall on *{t}* questions: **{label(winners[0])}** ({top:.3f}).")
    return "\n".join(out)


def full_report(rows, meta):
    ok = _ok(rows)
    types = []
    for r in ok:
        if r["rag_type"] not in types:
            types.append(r["rag_type"])
    s = f"# RAG benchmark report\n\nGenerated {datetime.datetime.now():%Y-%m-%d %H:%M}\n\n## Setup\n\n"
    s += f"- Corpus: {meta.get('n_docs', '?')} documents; evaluation set: {meta.get('n_questions', '?')} questions\n"
    if ok:
        c = ok[0]["config"]
        s += (f"- Base config: chunking={c['chunk_strategy']} ({c['chunk_size']} chars, overlap {c['chunk_overlap']}), "
              f"embedding={c['embed_model']}, top_k={c['top_k']}, candidate_k={c['candidate_k']}, generator={c['llm_backend']}\n")
    s += "\n## Results\n\n" + to_markdown_table(rows)
    s += "\nMetrics: Hit@k = any relevant doc retrieved; DocRec = fraction of relevant docs retrieved; Complete = all relevant docs retrieved (multi-hop); "
    s += "CtxRec = fraction of gold evidence strings present in the final context; CtxPrec = fraction of context passages from relevant docs; "
    s += "AnsAcc = answer contains a gold answer (only when generation is enabled).\n"
    s += "\n## Context recall by question type\n\n" + by_type_markdown(rows) + "\n## Key findings\n\n" + findings(rows) + "\n"
    s += "\n## Pros and cons\n\n| Architecture | Strengths | Weaknesses |\n|---|---|---|\n"
    for t in types:
        if t in PROS_CONS:
            n, p, c = PROS_CONS[t]
            s += f"| {n} | {p} | {c} |\n"
    s += "\n## LaTeX\n\n```latex\n" + to_latex(rows) + "```\n"
    return s
