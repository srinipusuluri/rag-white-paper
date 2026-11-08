"""Embedding back-ends: hashing, tfidf_lsa (offline), sentence-transformers, OpenAI, Ollama."""
import json, os, urllib.request, zlib
from collections import Counter
import numpy as np
from .textutil import tokenize

_ST_CACHE = {}


def _l2(M):
    n = np.linalg.norm(M, axis=1, keepdims=True)
    return M / np.maximum(n, 1e-12)


class HashingEmbedder:
    name = "hashing"

    def __init__(self, dim=256):
        self.dim = dim

    def fit(self, texts):
        return self

    def _vec(self, text):
        v = np.zeros(self.dim, dtype=np.float32)
        toks = tokenize(text)
        feats = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
        for f, c in Counter(feats).items():
            h = zlib.crc32(f.encode())
            v[h % self.dim] += (1 if (h >> 16) & 1 else -1) * (1 + np.log(c))
        return v

    def embed_docs(self, texts):
        return _l2(np.vstack([self._vec(t) for t in texts])) if texts else np.zeros((0, self.dim))

    embed_queries = embed_docs


class TfidfLsaEmbedder:
    name = "tfidf_lsa"

    def __init__(self, dim=256):
        self.dim = dim

    def fit(self, texts):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        self.vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), tokenizer=tokenize,
                                   token_pattern=None, lowercase=False)
        X = self.vec.fit_transform(texts)
        k = max(2, min(self.dim, X.shape[0] - 1, X.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=0).fit(X)
        return self

    def embed_docs(self, texts):
        return _l2(self.svd.transform(self.vec.transform(texts)).astype(np.float32))

    embed_queries = embed_docs


class STEmbedder:
    def __init__(self, model):
        self.name = "st:" + model
        if model not in _ST_CACHE:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise RuntimeError("pip install sentence-transformers to use st:* embedding models") from e
            _ST_CACHE[model] = SentenceTransformer(model)
        self.m = _ST_CACHE[model]
        self.qp = "query: " if "e5" in model else ("Represent this sentence for searching relevant passages: " if "bge" in model else "")
        self.dp = "passage: " if "e5" in model else ""

    def fit(self, texts):
        return self

    def embed_docs(self, texts):
        return _l2(self.m.encode([self.dp + t for t in texts], normalize_embeddings=False, show_progress_bar=False))

    def embed_queries(self, texts):
        return _l2(self.m.encode([self.qp + t for t in texts], show_progress_bar=False))


def _post(url, body, headers):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


class OpenAIEmbedder:
    def __init__(self, model):
        self.name = "openai:" + model
        self.model = model
        self.key = os.environ.get("OPENAI_API_KEY")
        if not self.key:
            raise RuntimeError("OPENAI_API_KEY not set")

    def fit(self, texts):
        return self

    def embed_docs(self, texts):
        out = []
        for i in range(0, len(texts), 64):
            r = _post("https://api.openai.com/v1/embeddings", {"model": self.model, "input": texts[i:i + 64]},
                      {"authorization": "Bearer " + self.key})
            out += [d["embedding"] for d in r["data"]]
        return _l2(np.array(out, dtype=np.float32))

    embed_queries = embed_docs


class OllamaEmbedder:
    def __init__(self, model):
        self.name = "ollama:" + model
        self.model = model
        self.host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

    def fit(self, texts):
        return self

    def embed_docs(self, texts):
        r = _post(self.host + "/api/embed", {"model": self.model, "input": texts}, {})
        return _l2(np.array(r["embeddings"], dtype=np.float32))

    embed_queries = embed_docs


def make_embedder(spec, dim=256):
    if spec == "hashing":
        return HashingEmbedder(dim)
    if spec == "tfidf_lsa":
        return TfidfLsaEmbedder(dim)
    kind, _, model = spec.partition(":")
    if kind == "st":
        return STEmbedder(model)
    if kind == "openai":
        return OpenAIEmbedder(model)
    if kind == "ollama":
        return OllamaEmbedder(model)
    raise ValueError(f"unknown embedding model {spec!r}")
