"""RAG pipeline: naive / sparse / hybrid / hybrid_rerank / graph / advanced, with step tracing."""
import re, threading, time
from collections import OrderedDict, defaultdict
import numpy as np

from .bm25 import BM25
from .chunking import chunk_documents
from .config import RAGConfig
from .embeddings import make_embedder, HashingEmbedder
from .graph import KnowledgeGraph
from .rerank import rerank as do_rerank
from .textutil import tokenize, sentences
from . import llm


class Bundle:
    pass


def _minmax(vals):
    vals = np.asarray(vals, dtype=float)
    if not len(vals):
        return vals
    lo, hi = vals.min(), vals.max()
    return (vals - lo) / (hi - lo) if hi > lo else np.ones_like(vals) * (1.0 if hi > 0 else 0.0)


def rrf(rank_lists, k):
    s = defaultdict(float)
    for lst in rank_lists:
        for r, cid in enumerate(lst):
            s[cid] += 1.0 / (k + r + 1)
    return sorted(s.items(), key=lambda x: -x[1])


class Trace:
    def __init__(self):
        self.steps = []
        self._t = time.perf_counter()

    def add(self, step, detail=""):
        now = time.perf_counter()
        self.steps.append({"step": step, "detail": detail, "ms": round((now - self._t) * 1000, 2)})
        self._t = time.perf_counter()

    def reset(self):
        self._t = time.perf_counter()


class RAGPipeline:
    def __init__(self, max_bundles=12):
        self.docs = OrderedDict()
        self.version = 0
        self.bundles = OrderedDict()
        self.max_bundles = max_bundles
        self.lock = threading.RLock()

    # ------------------------------------------------------------ corpus
    def set_docs(self, docs):
        with self.lock:
            self.docs = OrderedDict(docs)
            self.version += 1
            self.bundles.clear()

    def add_doc(self, doc_id, text):
        with self.lock:
            self.docs[doc_id] = text
            self.version += 1
            self.bundles.clear()

    def remove_doc(self, doc_id):
        with self.lock:
            self.docs.pop(doc_id, None)
            self.version += 1
            self.bundles.clear()

    # ------------------------------------------------------------ index
    def bundle(self, cfg, need_graph=False):
        with self.lock:
            key = (self.version,) + cfg.index_key()
            b = self.bundles.get(key)
            if b is None:
                b = self._build(cfg)
                self.bundles[key] = b
                while len(self.bundles) > self.max_bundles:
                    self.bundles.popitem(last=False)
            self.bundles.move_to_end(key)
            if need_graph and b.kg is None:
                t = time.perf_counter()
                b.kg = KnowledgeGraph([c.text for c in b.chunks])
                b.graph_ms = (time.perf_counter() - t) * 1000
            return b

    def _build(self, cfg):
        if not self.docs:
            raise RuntimeError("corpus is empty - load documents first")
        b = Bundle()
        t0 = time.perf_counter()
        sem_embed = None
        if cfg.chunk_strategy == "semantic":
            e = make_embedder(cfg.embed_model, cfg.embed_dim) if cfg.embed_model.startswith(("st:", "ollama:", "openai:")) \
                else HashingEmbedder(256)
            sem_embed = e.embed_docs
        b.chunks = chunk_documents(self.docs, cfg, sem_embed)
        t1 = time.perf_counter()
        texts = [c.text for c in b.chunks]
        b.embedder = make_embedder(cfg.embed_model, cfg.embed_dim).fit(texts)
        b.E = b.embedder.embed_docs(texts)
        t2 = time.perf_counter()
        b.bm25 = BM25(texts)
        b.kg = None
        b.graph_ms = 0.0
        b.doc_chunks = defaultdict(list)
        for c in b.chunks:
            b.doc_chunks[c.doc_id].append(c.id)
        b.chunk_ms, b.embed_ms = (t1 - t0) * 1000, (t2 - t1) * 1000
        b.bm25_ms = (time.perf_counter() - t2) * 1000
        b.avg_chunk_chars = float(np.mean([len(t) for t in texts])) if texts else 0
        return b

    def index_stats(self, cfg):
        b = self.bundle(cfg, need_graph=cfg.rag_type in ("graph",) or (cfg.rag_type == "advanced" and cfg.advanced_graph))
        return {"n_chunks": len(b.chunks), "avg_chunk_chars": round(b.avg_chunk_chars, 1),
                "chunk_ms": round(b.chunk_ms, 1), "embed_ms": round(b.embed_ms, 1), "bm25_ms": round(b.bm25_ms, 1),
                "graph_ms": round(b.graph_ms, 1), "embed_dim": int(b.E.shape[1]),
                "graph_nodes": b.kg.G.number_of_nodes() if b.kg else 0,
                "graph_edges": b.kg.G.number_of_edges() if b.kg else 0,
                "index_ms": round(b.chunk_ms + b.embed_ms + b.bm25_ms + b.graph_ms, 1)}

    # ------------------------------------------------------------ first-stage retrievers
    def _dense(self, b, q, n):
        s = b.E @ b.embedder.embed_queries([q])[0]
        idx = np.argsort(-s)[:n]
        return [(int(i), float(s[i])) for i in idx]

    def _sparse(self, b, q, cfg, n):
        s = b.bm25.scores(q, cfg.bm25_k1, cfg.bm25_b)
        idx = [i for i in np.argsort(-s)[:n] if s[i] > 0]
        return [(int(i), float(s[i])) for i in idx]

    def _hybrid(self, b, q, cfg, n, parts):
        d, s = self._dense(b, q, n), self._sparse(b, q, cfg, n)
        for c, v in d:
            parts[c]["dense"] = max(v, parts[c].get("dense", -9))
        for c, v in s:
            parts[c]["sparse"] = max(v, parts[c].get("sparse", -9))
        if cfg.fusion == "weighted":
            dn = dict(zip([c for c, _ in d], _minmax([v for _, v in d])))
            sn = dict(zip([c for c, _ in s], _minmax([v for _, v in s])))
            sc = {c: cfg.hybrid_alpha * dn.get(c, 0) + (1 - cfg.hybrid_alpha) * sn.get(c, 0) for c in set(dn) | set(sn)}
            fused = sorted(sc.items(), key=lambda x: -x[1])
        else:
            fused = rrf([[c for c, _ in d], [c for c, _ in s]], cfg.rrf_k)
        for c, v in fused:
            parts[c]["fused"] = v
        return fused[:n]

    # ------------------------------------------------------------ query transforms
    def _transform(self, b, q, cfg, parts):
        n = max(1, cfg.n_queries)
        use_llm = llm.available(cfg)
        t = cfg.query_transform
        if t == "none":
            return [q], "no transform"
        if t == "multi_query":
            if use_llm:
                try:
                    r = llm.complete(cfg, "You write search queries.", f"Write {n - 1} diverse alternative search queries for the "
                                     f"question below, one per line, no numbering.\n\nQuestion: {q}", 200)
                    alts = [l.strip("-• 0123456789.").strip() for l in r.splitlines() if l.strip()]
                    return ([q] + alts)[:n], "LLM rewrites"
                except Exception as e:
                    pass
            toks = tokenize(q)
            ents = re.findall(r"\b[A-Z][\w+-]*(?:\s+[A-Z][\w+-]*)*", q)
            rare = sorted(set(toks), key=lambda x: -b.bm25.idf(x))[:4]
            cands = [q, " ".join(toks), " ".join(e for e in ents if len(e) > 2), " ".join(rare)]
            out = []
            for c in cands:
                if c.strip() and c not in out:
                    out.append(c)
            return out[:n], "offline heuristic variants (keywords / entities / rarest terms)"
        if t == "hyde":
            if use_llm:
                try:
                    r = llm.complete(cfg, "You write short factual passages.", f"Write a short passage that would answer: {q}", 150)
                    return [q + " " + r], "LLM hypothetical document"
                except Exception:
                    pass
            top = self._hybrid(b, q, cfg, 3, defaultdict(dict))
            if top:
                return [q + " " + b.chunks[top[0][0]].text[:300]], "offline pseudo-relevance feedback (top-1 chunk appended)"
            return [q], "no feedback available"
        if t == "decompose":
            if use_llm:
                try:
                    r = llm.complete(cfg, "You decompose questions.", f"Break the question into at most {n} simple sub-questions, "
                                     f"one per line, no numbering.\n\nQuestion: {q}", 200)
                    subs = [l.strip("-• 0123456789.").strip() for l in r.splitlines() if l.strip()]
                    return [q] + subs[:n], "LLM sub-questions"
                except Exception:
                    pass
            parts_ = re.split(r"\b(?:that|which|who|whose|and|of the|where|whom)\b|[,;?]", q)
            subs = [p.strip() for p in parts_ if len(tokenize(p)) >= 2]
            out = [q] + [s for s in subs if s != q]
            return out[:n + 1], "offline clause splitting"
        return [q], ""

    # ------------------------------------------------------------ rerank / mmr / graph
    def _rerank(self, b, q, cfg, cand, parts):
        texts = [b.chunks[c].text for c in cand]
        sc = do_rerank(cfg, q, texts, b.bm25.idf)
        for c, v in zip(cand, sc):
            parts[c]["rerank"] = float(v)
        order = np.argsort(-sc, kind="stable")
        return [(cand[i], float(sc[i])) for i in order]

    def _mmr(self, b, ranked, k, lam):
        ids = [c for c, _ in ranked]
        rel = dict(zip(ids, _minmax([s for _, s in ranked])))
        chosen, rest = [], list(ids)
        while rest and len(chosen) < k:
            def val(c):
                red = max((float(b.E[c] @ b.E[x]) for x in chosen), default=0.0)
                return lam * rel[c] - (1 - lam) * red
            best = max(rest, key=val)
            chosen.append(best)
            rest.remove(best)
        sc = dict(ranked)
        return [(c, sc[c]) for c in chosen]

    def _graph(self, b, q, cfg, n, parts, trace):
        t = time.perf_counter()
        hy = self._hybrid(b, q, cfg, n, parts)
        trace.add("seed retrieval", f"hybrid top-{n} -> {cfg.graph_seed_k} seeds")
        sn = dict(zip([c for c, _ in hy], _minmax([v for _, v in hy])))
        seeds = {c: sn[c] + 1e-6 for c, _ in hy[:cfg.graph_seed_k]}
        ppr, info = b.kg.retrieve(q, seeds, cfg.graph_hops, cfg.graph_damping, cfg.graph_idf_power)
        mx = max(ppr.values(), default=1.0) or 1.0
        reached = sorted(set(ppr) | set(seeds))
        # query relevance of every reached chunk (graph = candidate generator, relevance = ranker)
        dsc = b.E[reached] @ b.embedder.embed_queries([q])[0]
        ssc = b.bm25.scores(q, cfg.bm25_k1, cfg.bm25_b)[reached]
        rel = 0.5 * _minmax(dsc) + 0.5 * _minmax(ssc)
        out = {}
        for c, r_ in zip(reached, rel):
            g = ppr.get(c, 0.0) / mx
            parts[c]["graph"] = g
            parts[c]["relevance"] = float(r_)
            out[c] = cfg.graph_weight * g + (1 - cfg.graph_weight) * float(r_)
        trace.add("graph expansion", f"query entities={info.get('query_entities')}, reached {info.get('reached')} chunks, "
                                      f"hops={cfg.graph_hops}, w={cfg.graph_weight}")
        return sorted(out.items(), key=lambda x: -x[1])

    # ------------------------------------------------------------ main retrieval
    def retrieve(self, query, cfg):
        cfg = cfg if isinstance(cfg, RAGConfig) else RAGConfig.from_dict(cfg)
        rt = cfg.rag_type
        needs_graph = rt == "graph" or (rt == "advanced" and cfg.advanced_graph)
        b = self.bundle(cfg, need_graph=needs_graph)
        tr = Trace()
        t0 = time.perf_counter()
        parts = defaultdict(dict)
        k, n = cfg.top_k, max(cfg.candidate_k, cfg.top_k)
        queries = [query]

        if rt == "naive":
            ranked = self._dense(b, query, k)
            for c, v in ranked:
                parts[c]["dense"] = v
            tr.add("dense search", f"cosine over {len(b.chunks)} chunks, {cfg.embed_model}")
        elif rt == "sparse":
            ranked = self._sparse(b, query, cfg, k)
            for c, v in ranked:
                parts[c]["sparse"] = v
            tr.add("BM25 search", f"k1={cfg.bm25_k1}, b={cfg.bm25_b}")
        elif rt == "hybrid":
            ranked = self._hybrid(b, query, cfg, n, parts)[:k]
            tr.add("dense+BM25 fusion", f"{cfg.fusion}" + (f" k={cfg.rrf_k}" if cfg.fusion == "rrf" else f" alpha={cfg.hybrid_alpha}"))
        elif rt == "hybrid_rerank":
            cand = self._hybrid(b, query, cfg, n, parts)
            tr.add("dense+BM25 fusion", f"{len(cand)} candidates")
            ranked = self._rerank(b, query, cfg, [c for c, _ in cand], parts)[:k]
            tr.add("re-rank", cfg.reranker)
        elif rt == "graph":
            ranked = self._graph(b, query, cfg, n, parts, tr)[:k]
        elif rt == "advanced":
            queries, why = self._transform(b, query, cfg, parts)
            tr.add("query transform", f"{cfg.query_transform}: {len(queries)} queries ({why})")
            lists = []
            for q in queries:
                lists.append([c for c, _ in self._hybrid(b, q, cfg, n, parts)])
            merged = rrf(lists, cfg.rrf_k) if len(lists) > 1 else [(c, 1.0 / (cfg.rrf_k + i + 1)) for i, c in enumerate(lists[0])]
            tr.add("multi-query retrieval", f"{len(lists)} hybrid searches merged by RRF -> {len(merged)} candidates")
            if cfg.advanced_graph:
                g = self._graph(b, query, cfg, n, parts, tr)
                merged = rrf([[c for c, _ in merged], [c for c, _ in g]], cfg.rrf_k)
                tr.add("graph fusion", f"{len(merged)} candidates after fusing graph list")
            merged = merged[:max(n, k)]
            if cfg.advanced_rerank:
                merged = self._rerank(b, query, cfg, [c for c, _ in merged], parts)
                tr.add("re-rank", cfg.reranker)
            ranked = self._mmr(b, merged, k, cfg.mmr_lambda) if cfg.use_mmr else merged[:k]
            if cfg.use_mmr:
                tr.add("MMR", f"lambda={cfg.mmr_lambda}")
        else:
            raise ValueError(f"unknown rag_type {rt}")

        hits = []
        for c, s in ranked[:k]:
            ch = b.chunks[c]
            hits.append({"chunk_id": c, "doc_id": ch.doc_id, "text": ch.text, "score": float(s),
                         "parts": {pk: round(float(pv), 4) for pk, pv in parts[c].items()}})
        contexts = self._contexts(b, hits, query, cfg, tr)
        return {"hits": hits, "contexts": contexts, "trace": tr.steps, "queries": queries,
                "retrieval_ms": round((time.perf_counter() - t0) * 1000, 2), "n_chunks": len(b.chunks)}

    # ------------------------------------------------------------ context assembly
    def _contexts(self, b, hits, query, cfg, tr):
        adv = cfg.rag_type == "advanced"
        ctx, seen = [], set()

        def add(cid, source, score):
            ch = b.chunks[cid]
            text = ch.parent_text or ch.text
            if text in seen:
                return
            seen.add(text)
            ctx.append({"chunk_id": cid, "doc_id": ch.doc_id, "text": text, "source": source, "score": score, "index": ch.index})

        for h in hits:
            add(h["chunk_id"], "retrieved", h["score"])
        if adv and cfg.context_window > 0:
            for h in hits:
                ch = b.chunks[h["chunk_id"]]
                ids = b.doc_chunks[ch.doc_id]
                for off in range(1, cfg.context_window + 1):
                    for j in (ch.index - off, ch.index + off):
                        if 0 <= j < len(ids):
                            add(ids[j], "expanded", 0.0)
            tr.add("context window", f"±{cfg.context_window} neighbours -> {len(ctx)} passages")
        if adv and cfg.compress:
            qt = set(tokenize(query))
            tot = sum(b.bm25.idf(t) for t in qt) or 1.0
            for c in ctx:
                ss = sentences(c["text"])
                sc = [sum(b.bm25.idf(t) for t in qt & set(tokenize(s))) / tot for s in ss]
                keep = [s for s, v in zip(ss, sc) if v >= cfg.compress_min_overlap] or ([ss[int(np.argmax(sc))]] if ss else [])
                c["text"] = " ".join(keep)
            tr.add("compression", f"min overlap {cfg.compress_min_overlap}")
        return ctx

    # ------------------------------------------------------------ generation
    def generate(self, query, contexts, cfg):
        cfg = cfg if isinstance(cfg, RAGConfig) else RAGConfig.from_dict(cfg)
        t = time.perf_counter()
        if not contexts:
            return {"answer": "No relevant context retrieved.", "generation_ms": 0.0, "backend": cfg.llm_backend}
        if cfg.llm_backend == "extractive":
            qt = set(tokenize(query))
            idf = lambda w: 1.0
            try:
                b = next(reversed(self.bundles.values()))
                idf = b.bm25.idf
            except StopIteration:
                pass
            cands = []
            for i, c in enumerate(contexts):
                for s in sentences(c["text"]):
                    st = set(tokenize(s))
                    cands.append((sum(idf(w) for w in qt & st) / (1 + 0.1 * len(st)), i, s))
            cands.sort(key=lambda x: -x[0])
            top = cands[:2]
            ans = " ".join(f"{s} [{i + 1}]" for _, i, s in top)
            return {"answer": ans, "generation_ms": round((time.perf_counter() - t) * 1000, 2), "backend": "extractive"}
        prompt = "\n\n".join(f"[{i + 1}] ({c['doc_id']}) {c['text']}" for i, c in enumerate(contexts))
        try:
            ans = llm.complete(cfg, cfg.system_prompt, f"Context:\n{prompt}\n\nQuestion: {query}\nAnswer:")
        except Exception as e:
            ans = f"[generation error: {e}]"
        return {"answer": ans, "generation_ms": round((time.perf_counter() - t) * 1000, 2), "backend": cfg.llm_backend,
                "prompt_chars": len(prompt)}

    def query(self, query, cfg):
        cfg = cfg if isinstance(cfg, RAGConfig) else RAGConfig.from_dict(cfg)
        r = self.retrieve(query, cfg)
        r["generation"] = self.generate(query, r["contexts"], cfg)
        r["config"] = cfg.to_dict()
        return r
