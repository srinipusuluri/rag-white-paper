"""Turn results/experiments.json into LaTeX tables (paper/tables.tex) + a stats summary."""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "results" / "experiments.json").read_text())["experiments"]
rng = np.random.default_rng(0)
B = 10000


def arr(e, k):
    return np.array([r[k] for r in e["rows"]], float)


def ci(x):
    n = len(x)
    idx = rng.integers(0, n, (B, n))
    m = x[idx].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def paired(a, b):
    """mean diff a-b, 95% CI, two-sided bootstrap p (H0: diff=0, centred resampling)."""
    d = a - b
    n = len(d)
    idx = rng.integers(0, n, (B, n))
    bm = d[idx].mean(1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    p = float((np.abs(bm - d.mean()) >= abs(d.mean()) - 1e-12).mean()) if d.any() else 1.0
    return d.mean(), lo, hi, p


def find(exp, name):
    return next(e for e in R[exp] if e["name"] == name)


def f(x):
    return f"{x:.2f}"


def fc(e, k):
    x = arr(e, k)
    lo, hi = ci(x)
    return f"{x.mean():.2f} [{lo:.2f}, {hi:.2f}]"


out = []
tb = lambda s: out.append(s)
tex = lambda s: s.replace("_", r"\_")

# ---- T1 architectures on BGE
BGE = "st:BAAI/bge-small-en-v1.5"
archs = [("naive", "Naive (dense)"), ("sparse", "Sparse (BM25)"), ("hybrid", "Hybrid (RRF)"),
         ("hybrid_rerank", "Hybrid + lexical rerank"), ("hybrid_rerank_ce", "Hybrid + cross-encoder"),
         ("graph", "Graph (PPR)"), ("advanced", "Advanced (default preset)"), ("advanced_ce", "Advanced + cross-encoder")]
tb(r"\begin{table}[!htbp]\centering\small")
tb(r"\caption{Retrieval architectures on the 124-document corpus (18 questions, BGE-small embeddings, top-$k$=4). Mean over questions; Context Recall shows a 95\% bootstrap CI. Latency is the mean of a single warm run per question, so only coarse differences are meaningful.}\label{tab:arch}")
tb(r"\begin{tabular}{@{}lccccr@{}}\toprule")
tb(r"Architecture & Hit@4 & Complete & MRR & Context Recall [95\% CI] & ms \\\midrule")
for key, lab in archs:
    e = find("E1_arch", f"{key}|{BGE}")
    tb(f"{lab} & {f(arr(e,'hit').mean())} & {f(arr(e,'complete').mean())} & {f(arr(e,'mrr').mean())} & {fc(e,'ctx_recall')} & {arr(e,'retrieval_ms').mean():.0f} \\\\")
tb(r"\bottomrule\end{tabular}\end{table}")

# ---- T2 embedder x arch (Context Recall)
embs = [("tfidf_lsa", "TF-IDF+LSA"), ("st:all-MiniLM-L6-v2", "MiniLM-L6"), (BGE, "BGE-small")]
tb(r"\begin{table}[!htbp]\centering\small")
tb(r"\caption{Effect of the embedding model: mean Context Recall (and Complete in parentheses) per architecture. Sparse retrieval does not use embeddings, so its row is constant.}\label{tab:emb}")
tb(r"\begin{tabular}{@{}lccc@{}}\toprule Architecture & " + " & ".join(l for _, l in embs) + r" \\\midrule")
for key, lab in archs[:4] + archs[5:7]:
    cells = []
    for em, _ in embs:
        e = find("E1_arch", f"{key}|{em}")
        cells.append(f"{arr(e,'ctx_recall').mean():.2f} ({arr(e,'complete').mean():.2f})")
    tb(f"{lab} & " + " & ".join(cells) + r" \\")
tb(r"\bottomrule\end{tabular}\end{table}")

# ---- T3 by question type
tb(r"\begin{table}[!htbp]\centering\small")
tb(r"\caption{Context Recall by question type (6 questions each; BGE-small). Differences within a type are based on only six questions.}\label{tab:type}")
tb(r"\begin{tabular}{@{}lccc@{}}\toprule Architecture & Keyword & Semantic & Multi-hop \\\midrule")
for key, lab in archs:
    e = find("E1_arch", f"{key}|{BGE}")
    rows = e["rows"]
    c = [np.mean([r["ctx_recall"] for r in rows if r["type"] == t]) for t in ["keyword", "semantic", "multihop"]]
    tb(f"{lab} & " + " & ".join(f(x) for x in c) + r" \\")
tb(r"\bottomrule\end{tabular}\end{table}")

# ---- T4 paired comparisons vs hybrid
base = find("E1_arch", f"hybrid|{BGE}")
tb(r"\begin{table}[!htbp]\centering\small")
tb(r"\caption{Paired bootstrap comparisons against the hybrid (RRF) baseline on Context Recall (BGE-small, 10{,}000 resamples). $\Delta$ is the mean per-question difference; $p$ is a two-sided bootstrap $p$-value (unadjusted for multiple comparisons).}\label{tab:paired}")
tb(r"\begin{tabular}{@{}lcc@{}}\toprule Method & $\Delta$ Context Recall [95\% CI] & $p$ \\\midrule")
for key, lab in [("naive", "Naive (dense)"), ("sparse", "Sparse (BM25)"), ("hybrid_rerank", "Hybrid + lexical rerank"),
                 ("hybrid_rerank_ce", "Hybrid + cross-encoder"), ("graph", "Graph (PPR)"), ("advanced", "Advanced (default)")]:
    e = find("E1_arch", f"{key}|{BGE}")
    d, lo, hi, p = paired(arr(e, "ctx_recall"), arr(base, "ctx_recall"))
    tb(f"{lab} & {d:+.2f} [{lo:+.2f}, {hi:+.2f}] & {p:.3f} \\\\")
tb(r"\bottomrule\end{tabular}\end{table}")

# ---- T5 sweeps
sweeps = [("E2_chunk_size", "Chunk size (chars)", lambda n: n.split("=")[1], "hybrid"),
          ("E2_strategy", "Chunking strategy", lambda n: n.split("=")[1], "hybrid"),
          ("E3_topk", "top-$k$", lambda n: n.split("=")[1], "hybrid+rerank"),
          ("E3_pool", "Candidate pool", lambda n: n.split("=")[1], "hybrid+rerank"),
          ("E4_alpha", r"Weighted fusion $\alpha$", lambda n: n.split("=")[1], "hybrid"),
          ("E4_rrfk", "RRF $c$", lambda n: n.split("=")[1], "hybrid"),
          ("E7_graph_hops", "Graph hops", lambda n: n.split("=")[1], "graph"),
          ("E7_graph_idf", "Graph idf power", lambda n: n.split("=")[1], "graph")]
tb(r"\begin{table}[!htbp]\centering\small")
tb(r"\caption{One-factor-at-a-time sweeps (BGE-small; other settings at defaults). Context Recall shows a 95\% bootstrap CI. Chunk overlap (0--100) and chunking strategy (fixed, recursive, sentence, semantic, parent--child) produced identical or near-identical results on this corpus and are summarised in the text.}\label{tab:sweeps}")
tb(r"\begin{tabular}{@{}llccc@{}}\toprule Parameter & Value & Hit@4 & Complete & Context Recall [95\% CI] \\\midrule")
for exp, lab, vf, _ in sweeps:
    if exp == "E2_strategy":
        continue
    first = True
    for e in R[exp]:
        tb(f"{lab if first else ''} & {vf(e['name'])} & {f(arr(e,'hit').mean())} & {f(arr(e,'complete').mean())} & {fc(e,'ctx_recall')} \\\\")
        first = False
    tb(r"\midrule")
out[-1] = r"\bottomrule\end{tabular}\end{table}"

# ---- T6 BM25 grid (MRR)
k1s = [0.6, 1.2, 1.5, 2.0, 3.0]
bs = [0.0, 0.25, 0.5, 0.75, 1.0]
tb(r"\begin{table}[!htbp]\centering\small")
tb(r"\caption{BM25 grid: MRR for $k_1\times b$ (sparse retrieval, chunk size 400). Hit@4, Complete and Context Recall were identical (0.78, 0.61, 0.71) in all 25 cells.}\label{tab:bm25}")
tb(r"\begin{tabular}{@{}l" + "c" * len(bs) + r"@{}}\toprule $k_1\backslash b$ & " + " & ".join(str(b) for b in bs) + r" \\\midrule")
for k1 in k1s:
    tb(f"{k1} & " + " & ".join(f(arr(find('E5_bm25', f'k1={k1},b={b}'), 'mrr').mean()) for b in bs) + r" \\")
tb(r"\bottomrule\end{tabular}\end{table}")

# ---- T7 advanced ablation
full = find("E6_adv", "full pipeline")
tb(r"\begin{table}[!htbp]\centering\small")
tb(r"\caption{Ablation of the advanced pipeline (BGE-small, lexical reranker). Each row changes one component of the full preset (multi-query, rerank, graph fusion, MMR, $\pm1$ neighbour window). $\Delta$ is Context Recall relative to the full pipeline with paired-bootstrap 95\% CI.}\label{tab:abl}")
tb(r"\begin{tabular}{@{}lcccc@{}}\toprule Variant & Hit@4 & Complete & Context Recall & $\Delta$ [95\% CI] \\\midrule")
tb(f"Full pipeline & {f(arr(full,'hit').mean())} & {f(arr(full,'complete').mean())} & {f(arr(full,'ctx_recall').mean())} & -- \\\\")
for e in R["E6_adv"]:
    if e["name"] == "full pipeline":
        continue
    d, lo, hi, p = paired(arr(e, "ctx_recall"), arr(full, "ctx_recall"))
    tb(f"{e['name']} & {f(arr(e,'hit').mean())} & {f(arr(e,'complete').mean())} & {f(arr(e,'ctx_recall').mean())} & {d:+.2f} [{lo:+.2f}, {hi:+.2f}] \\\\")
tb(r"\bottomrule\end{tabular}\end{table}")

(ROOT / "paper" / "tables.tex").write_text("\n".join(out))
# plain-text summary for sanity checks
print("n tables:", sum(s.startswith(r"\begin{table}") for s in out))
for key, lab in archs:
    e = find("E1_arch", f"{key}|{BGE}")
    print(f"{lab:28s} index={e['index']['n_chunks']} chunks")

# split into the two LaTeX include files used by the paper
import re
tabs = re.findall(r"\\begin\{table\}.*?\\end\{table\}", "\n".join(out), flags=re.S)
(ROOT / "paper" / "tables_arch.tex").write_text("\n".join(tabs[:4]))
(ROOT / "paper" / "tables_rest.tex").write_text("\n".join(tabs[4:]))
