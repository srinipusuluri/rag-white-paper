"""Re-rankers: offline lexical feature scorer, sentence-transformers CrossEncoder, LLM pointwise scorer."""
import math, re
import numpy as np
from .textutil import tokenize
from . import llm

_CE = {}


def lexical(query, texts, idf):
    """idf-weighted query-term coverage + bigram match + proximity bonus. Cheap stand-in for a cross-encoder."""
    q = tokenize(query)
    qset = set(q)
    qbi = set(zip(q, q[1:]))
    tot = sum(idf(t) for t in qset) or 1.0
    out = []
    for t in texts:
        toks = tokenize(t)
        tset = set(toks)
        cov = sum(idf(x) for x in qset if x in tset) / tot
        bi = len(qbi & set(zip(toks, toks[1:]))) / (len(qbi) or 1)
        # proximity: smallest window containing the matched query terms
        pos = {}
        for i, x in enumerate(toks):
            if x in qset:
                pos.setdefault(x, []).append(i)
        prox = 0.0
        if len(pos) > 1:
            allp = sorted((p, w) for w, ps in pos.items() for p in ps)
            need, best, cnt, l = len(pos), 10 ** 9, {}, 0
            for r, (p, w) in enumerate(allp):
                cnt[w] = cnt.get(w, 0) + 1
                while len(cnt) == need:
                    best = min(best, p - allp[l][0] + 1)
                    lw = allp[l][1]
                    cnt[lw] -= 1
                    if not cnt[lw]:
                        del cnt[lw]
                    l += 1
            prox = need / best if best < 10 ** 9 else 0.0
        out.append(0.6 * cov + 0.2 * bi + 0.2 * prox)
    return np.array(out)


def cross_encoder(model, query, texts):
    if model not in _CE:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as e:
            raise RuntimeError("pip install sentence-transformers to use ce:* rerankers") from e
        _CE[model] = CrossEncoder(model)
    return np.array(_CE[model].predict([(query, t) for t in texts]), dtype=float)


def llm_score(cfg, query, texts):
    out = []
    for t in texts:
        r = llm.complete(cfg, "Rate how useful the passage is for answering the question. Reply with one integer 0-10.",
                         f"Question: {query}\n\nPassage: {t}\n\nScore:", max_tokens=5)
        m = re.search(r"\d+", r)
        out.append(float(m.group()) if m else 0.0)
    return np.array(out)


def rerank(cfg, query, texts, idf):
    r = cfg.reranker
    if r == "lexical":
        return lexical(query, texts, idf)
    if r.startswith("ce:"):
        return cross_encoder(r[3:], query, texts)
    if r == "llm":
        if not llm.available(cfg):
            raise RuntimeError("reranker=llm requires an LLM generator backend")
        return llm_score(cfg, query, texts)
    raise ValueError(f"unknown reranker {r!r}")
