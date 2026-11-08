"""Single source of truth for hyper-parameters. The UI is generated from SCHEMA."""
from dataclasses import dataclass, fields, asdict

DEFAULT_SYSTEM = ("Answer the question using ONLY the numbered context passages. Cite passages like [1]. "
                  "If the context is insufficient, say so.")

RAG_TYPES = ["naive", "sparse", "hybrid", "hybrid_rerank", "graph", "advanced"]


@dataclass
class RAGConfig:
    # --- chunking
    chunk_strategy: str = "recursive"
    chunk_size: int = 400
    chunk_overlap: int = 50
    parent_chunk_size: int = 1200
    semantic_threshold: float = 0.25
    # --- embedding
    embed_model: str = "tfidf_lsa"
    embed_dim: int = 256
    # --- pipeline
    rag_type: str = "hybrid"
    top_k: int = 4
    candidate_k: int = 20
    # --- sparse
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    # --- hybrid
    fusion: str = "rrf"
    hybrid_alpha: float = 0.5
    rrf_k: int = 60
    # --- rerank
    reranker: str = "lexical"
    # --- graph
    graph_hops: int = 2
    graph_seed_k: int = 2
    graph_damping: float = 0.85
    graph_weight: float = 0.4
    graph_idf_power: float = 2.0
    # --- advanced
    query_transform: str = "multi_query"
    n_queries: int = 3
    advanced_rerank: bool = True
    advanced_graph: bool = False
    use_mmr: bool = True
    mmr_lambda: float = 0.7
    context_window: int = 0
    compress: bool = False
    compress_min_overlap: float = 0.15
    # --- generation
    llm_backend: str = "extractive"
    llm_model: str = "claude-sonnet-5-5"
    temperature: float = 0.0
    max_tokens: int = 400
    system_prompt: str = DEFAULT_SYSTEM

    @classmethod
    def from_dict(cls, d):
        d = d or {}
        out = {}
        for f in fields(cls):
            if f.name in d and d[f.name] is not None:
                v = d[f.name]
                try:
                    if f.type in (int, "int"):
                        v = int(float(v))
                    elif f.type in (float, "float"):
                        v = float(v)
                    elif f.type in (bool, "bool"):
                        v = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes", "on")
                    else:
                        v = str(v)
                except (TypeError, ValueError):
                    continue
                out[f.name] = v
        return cls(**out)

    def to_dict(self):
        return asdict(self)

    def chunk_key(self):
        return (self.chunk_strategy, self.chunk_size, self.chunk_overlap,
                self.parent_chunk_size if self.chunk_strategy == "parent_child" else 0,
                self.semantic_threshold if self.chunk_strategy == "semantic" else 0)

    def index_key(self):
        return self.chunk_key() + (self.embed_model, self.embed_dim)


EMBED_OPTIONS = ["hashing", "tfidf_lsa", "st:all-MiniLM-L6-v2", "st:BAAI/bge-small-en-v1.5",
                 "st:intfloat/e5-small-v2", "openai:text-embedding-3-small", "ollama:nomic-embed-text"]

_ALL = None
_ADV = {"rag_type": ["advanced"]}
_RERANK = {"rag_type": ["hybrid_rerank", "advanced"]}
_HYB = {"rag_type": ["hybrid", "hybrid_rerank", "advanced", "graph"]}
_SPARSE = {"rag_type": ["sparse", "hybrid", "hybrid_rerank", "advanced", "graph"]}
_DENSE = {"rag_type": ["naive", "hybrid", "hybrid_rerank", "advanced", "graph"]}


def S(key, group, label, kind, help="", options=None, min=None, max=None, step=None, show_when=None):
    return dict(key=key, group=group, label=label, kind=kind, help=help, options=options, min=min, max=max,
                step=step, show_when=show_when)


SCHEMA = [
    S("rag_type", "Pipeline", "RAG type", "select", "Which retrieval architecture to run.", RAG_TYPES),
    S("top_k", "Pipeline", "top-k (final contexts)", "int", "Chunks passed to the generator.", min=1, max=20, step=1),
    S("candidate_k", "Pipeline", "candidate pool size", "int", "First-stage candidates before fusion/re-ranking.",
      min=5, max=100, step=5, show_when={"rag_type": ["hybrid", "hybrid_rerank", "advanced", "graph"]}),

    S("chunk_strategy", "Chunking", "Strategy", "select",
      "fixed = sliding window; recursive = paragraph/sentence aware; sentence = sentence packing; "
      "semantic = break where adjacent-sentence similarity drops; parent_child = index small, return large.",
      ["fixed", "recursive", "sentence", "semantic", "parent_child"]),
    S("chunk_size", "Chunking", "Chunk size (chars)", "int", min=80, max=3000, step=20),
    S("chunk_overlap", "Chunking", "Chunk overlap (chars)", "int", min=0, max=500, step=10,
      show_when={"chunk_strategy": ["fixed", "recursive", "sentence"]}),
    S("parent_chunk_size", "Chunking", "Parent chunk size (chars)", "int", min=300, max=6000, step=100,
      show_when={"chunk_strategy": ["parent_child"]}),
    S("semantic_threshold", "Chunking", "Semantic break threshold", "float",
      "Start a new chunk when adjacent-sentence cosine < threshold.", min=0, max=1, step=0.05,
      show_when={"chunk_strategy": ["semantic"]}),

    S("embed_model", "Embedding", "Embedding model", "combo",
      "hashing = feature hashing (no training); tfidf_lsa = TF-IDF + SVD fitted on corpus; st:* needs "
      "sentence-transformers; openai:/ollama: call external services. Type any st:/openai:/ollama: model id.",
      EMBED_OPTIONS, show_when=_DENSE),
    S("embed_dim", "Embedding", "Dimension (hashing / LSA)", "int", min=32, max=2048, step=32,
      show_when={"embed_model": ["hashing", "tfidf_lsa"], "rag_type": _DENSE["rag_type"]}),

    S("bm25_k1", "Sparse (BM25)", "k1", "float", "Term-frequency saturation.", min=0.2, max=3, step=0.1, show_when=_SPARSE),
    S("bm25_b", "Sparse (BM25)", "b", "float", "Length normalisation.", min=0, max=1, step=0.05, show_when=_SPARSE),

    S("fusion", "Hybrid", "Fusion", "select", "rrf = reciprocal rank fusion; weighted = min-max normalised score blend.",
      ["rrf", "weighted"], show_when=_HYB),
    S("hybrid_alpha", "Hybrid", "alpha (dense weight)", "float", "Weighted fusion: alpha*dense + (1-alpha)*sparse.",
      min=0, max=1, step=0.05, show_when={"fusion": ["weighted"], "rag_type": _HYB["rag_type"]}),
    S("rrf_k", "Hybrid", "RRF k", "int", min=1, max=200, step=1, show_when={"fusion": ["rrf"], "rag_type": _HYB["rag_type"]}),

    S("reranker", "Re-ranking", "Re-ranker", "combo",
      "lexical = idf-weighted coverage + bigram/proximity features (offline); ce:<model> = sentence-transformers "
      "CrossEncoder (e.g. ce:cross-encoder/ms-marco-MiniLM-L-6-v2); llm = LLM-scored relevance.",
      ["lexical", "ce:cross-encoder/ms-marco-MiniLM-L-6-v2", "llm"], show_when=_RERANK),

    S("graph_hops", "Graph", "Hops", "int", "Entity hops (chunk→entity→chunk) from seeds.", min=0, max=4, step=1,
      show_when={"rag_type": ["graph"]}),
    S("graph_seed_k", "Graph", "Seed chunks", "int", min=1, max=10, step=1, show_when={"rag_type": ["graph"]}),
    S("graph_damping", "Graph", "PageRank damping", "float", min=0.1, max=0.99, step=0.01, show_when={"rag_type": ["graph"]}),
    S("graph_idf_power", "Graph", "Rare-entity emphasis (idf power)", "float",
      "Edge weight = idf^power; higher favours rare, informative entities over hub entities.", min=0, max=4, step=0.5,
      show_when={"rag_type": ["graph"]}),
    S("graph_weight", "Graph", "Graph score weight", "float", "final = w*graph + (1-w)*seed score.", min=0, max=1,
      step=0.05, show_when={"rag_type": ["graph"]}),

    S("query_transform", "Advanced", "Query transform", "select",
      "multi_query = several rewrites merged by RRF; hyde = hypothetical-document retrieval; decompose = sub-questions. "
      "Uses the LLM if configured, otherwise an offline heuristic.", ["none", "multi_query", "hyde", "decompose"], show_when=_ADV),
    S("n_queries", "Advanced", "# query variants", "int", min=1, max=8, step=1,
      show_when={"rag_type": ["advanced"], "query_transform": ["multi_query"]}),
    S("advanced_rerank", "Advanced", "Re-rank (uses re-ranker above)", "bool", show_when=_ADV),
    S("advanced_graph", "Advanced", "Add graph expansion", "bool", "Fuse graph retrieval into the candidate list.", show_when=_ADV),
    S("use_mmr", "Advanced", "MMR diversification", "bool", show_when=_ADV),
    S("mmr_lambda", "Advanced", "MMR lambda", "float", "1 = pure relevance, 0 = pure diversity.", min=0, max=1, step=0.05,
      show_when={"rag_type": ["advanced"], "use_mmr": ["true"]}),
    S("context_window", "Advanced", "Context window (± neighbour chunks)", "int", min=0, max=3, step=1, show_when=_ADV),
    S("compress", "Advanced", "Contextual compression", "bool", "Drop low-overlap sentences from each context.", show_when=_ADV),
    S("compress_min_overlap", "Advanced", "Compression min overlap", "float", min=0, max=1, step=0.05,
      show_when={"rag_type": ["advanced"], "compress": ["true"]}),

    S("llm_backend", "Generation", "Generator", "select",
      "extractive = offline sentence selection. Others need an API key env var (ANTHROPIC_API_KEY / OPENAI_API_KEY) or a local Ollama.",
      ["extractive", "anthropic", "openai", "ollama"]),
    S("llm_model", "Generation", "Model id", "text", show_when={"llm_backend": ["anthropic", "openai", "ollama"]}),
    S("temperature", "Generation", "Temperature", "float", min=0, max=1.5, step=0.1, show_when={"llm_backend": ["anthropic", "openai", "ollama"]}),
    S("max_tokens", "Generation", "Max tokens", "int", min=50, max=4000, step=50, show_when={"llm_backend": ["anthropic", "openai", "ollama"]}),
    S("system_prompt", "Generation", "System prompt", "textarea", show_when={"llm_backend": ["anthropic", "openai", "ollama"]}),
]

# Presets: one canonical configuration per RAG family (used by the UI buttons and by the benchmark)
PRESETS = {
    "naive": dict(rag_type="naive"),
    "sparse": dict(rag_type="sparse"),
    "hybrid": dict(rag_type="hybrid"),
    "hybrid_rerank": dict(rag_type="hybrid_rerank"),
    "graph": dict(rag_type="graph"),
    "advanced": dict(rag_type="advanced", query_transform="multi_query", use_mmr=True, advanced_rerank=True,
                     advanced_graph=True, context_window=1),
}
