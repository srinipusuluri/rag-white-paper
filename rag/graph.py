"""Entity-chunk knowledge graph + personalised PageRank retrieval (a light GraphRAG 'local search')."""
import math, re
from collections import Counter, defaultdict
import networkx as nx
from .textutil import STOP

_W = r"[A-Z][\w+]*(?:-[\w+]+)*"
_cap = re.compile(r"\b" + _W + r"(?:[ \t]+(?:(?:of|the|and|de|von)[ \t]+)?" + _W + r")*")
_code = re.compile(r"\b[A-Za-z]{1,4}-\d+[A-Za-z0-9]*\b|\b[A-Z][A-Za-z+]*\+\b")


def extract_entities(text, lower_vocab):
    ents = set()
    for m in _cap.finditer(text):
        e = m.group().strip()
        words = e.split()
        # strip leading sentence-initial common words (e.g. "If", "The", "Customers")
        while words and (words[0].lower() in STOP or (words[0].lower() in lower_vocab and len(words) > 1)):
            words = words[1:]
        if len(words) == 1 and (words[0].lower() in STOP or words[0].lower() in lower_vocab):
            continue
        if words:
            e = " ".join(words).strip(" -")
            if len(e) > 2:
                ents.add(e.lower())
    for m in _code.finditer(text):
        ents.add(m.group().lower())
    return ents


class KnowledgeGraph:
    def __init__(self, chunk_texts):
        n = len(chunk_texts)
        vocab = Counter()
        for t in chunk_texts:
            for w in re.findall(r"\b[a-z]{3,}\b", t):
                vocab[w] += 1
        lower_vocab = {w for w, c in vocab.items() if c >= 1}
        self.chunk_entities = [extract_entities(t, lower_vocab) for t in chunk_texts]
        df = Counter(e for es in self.chunk_entities for e in es)
        self.df = df
        self.n = n
        G = nx.Graph()
        for i, es in enumerate(self.chunk_entities):
            G.add_node(("c", i))
            for e in es:
                w = math.log(1 + n / df[e])  # rare entities are stronger links than hubs
                G.add_edge(("c", i), ("e", e), weight=w)
        self.G = G

    def query_entities(self, query):
        q = query.lower()
        return [e for e in self.df if re.search(r"(?<!\w)" + re.escape(e) + r"(?!\w)", q)]

    def retrieve(self, query, seed_scores, hops, damping, idf_power=2.0):
        """seed_scores: {chunk_id: score>0}. Returns {chunk_id: ppr score} and info dict."""
        qents = self.query_entities(query)
        seeds = dict(seed_scores)
        for e in qents:
            for nb in self.G.neighbors(("e", e)):
                seeds[nb[1]] = seeds.get(nb[1], 0) + 0.5 * max(seed_scores.values(), default=1.0)
        if not seeds:
            return {}, {"query_entities": qents, "reached": 0}
        start = [("c", c) for c in seeds]
        depth = {s: 0 for s in start}
        frontier = list(start)
        for h in range(max(0, hops) * 2):
            nxt = []
            for u in frontier:
                for v in self.G.neighbors(u):
                    if v not in depth:
                        depth[v] = depth[u] + 1
                        nxt.append(v)
            frontier = nxt
        sub = nx.Graph()
        sub.add_nodes_from(depth.keys())
        for u in depth:
            for v, d in self.G[u].items():
                if v in depth:
                    sub.add_edge(u, v, weight=d["weight"] ** idf_power)
        tot = sum(seeds.values())
        pers = {("c", c): s / tot for c, s in seeds.items()}
        pr = nx.pagerank(sub, alpha=damping, personalization={n: pers.get(n, 0.0) for n in sub.nodes}, weight="weight")
        res = {n[1]: s for n, s in pr.items() if n[0] == "c"}
        return res, {"query_entities": qents, "seeds": len(seeds), "reached": len(res),
                     "graph_nodes": self.G.number_of_nodes(), "graph_edges": self.G.number_of_edges()}
