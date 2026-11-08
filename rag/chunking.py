"""Chunking strategies. All sizes are in characters."""
import re
from dataclasses import dataclass
import numpy as np
from .textutil import sentences


@dataclass
class Chunk:
    id: int
    doc_id: str
    text: str
    index: int            # position within its document
    parent_text: str = ""  # populated for parent_child


def _snap(text, i, direction):
    """Move boundary i to nearest whitespace (direction -1 left / +1 right)."""
    n = len(text)
    i = max(0, min(i, n))
    while 0 < i < n and not text[i].isspace():
        i += direction
        if i <= 0 or i >= n:
            break
    return max(0, min(i, n))


def fixed(text, size, overlap):
    out, i, n = [], 0, len(text)
    while i < n:
        j = min(n, i + size)
        if j < n:
            j2 = _snap(text, j, -1)
            j = j2 if j2 > i else j
        piece = text[i:j].strip()
        if piece:
            out.append(piece)
        if j >= n:
            break
        nxt = _snap(text, j - overlap, 1) if overlap > 0 else j
        i = nxt if nxt > i else j
    return out


def _pack(units, size, overlap, joiner=" "):
    """Greedy-pack units into chunks <= size, carrying trailing units as overlap."""
    out, cur = [], []
    cur_len = 0
    for u in units:
        if cur and cur_len + len(u) + len(joiner) > size:
            out.append(joiner.join(cur))
            keep, kl = [], 0
            for x in reversed(cur):
                if kl + len(x) > overlap:
                    break
                keep.insert(0, x)
                kl += len(x) + len(joiner)
            cur, cur_len = keep, kl
        cur.append(u)
        cur_len += len(u) + len(joiner)
    if cur:
        out.append(joiner.join(cur))
    return [o.strip() for o in out if o.strip()]


def recursive(text, size, overlap, seps=("\n\n", "\n", ". ", " ")):
    def split(t, level):
        if len(t) <= size or level >= len(seps):
            return [t] if len(t) <= size else fixed(t, size, 0)
        parts = [p for p in t.split(seps[level]) if p.strip()]
        if len(parts) == 1:
            return split(t, level + 1)
        units = []
        for p in parts:
            units.extend(split(p, level + 1) if len(p) > size else [p])
        return units
    units = split(text, 0)
    sep = " "
    return _pack(units, size, overlap, joiner=sep if not text.count("\n\n") else "\n")


def sentence(text, size, overlap):
    return _pack(sentences(text), size, overlap)


def semantic(text, size, threshold, embed_fn):
    sents = sentences(text)
    if len(sents) < 2:
        return sents
    E = embed_fn(sents)
    out, cur, cur_len = [], [sents[0]], len(sents[0])
    for i in range(1, len(sents)):
        sim = float(E[i - 1] @ E[i])
        if sim < threshold or cur_len + len(sents[i]) > size:
            out.append(" ".join(cur))
            cur, cur_len = [], 0
        cur.append(sents[i])
        cur_len += len(sents[i]) + 1
    if cur:
        out.append(" ".join(cur))
    return out


def chunk_documents(docs, cfg, embed_fn=None):
    """docs: dict doc_id -> text. Returns list[Chunk]."""
    chunks = []
    for doc_id, text in docs.items():
        text = text.replace("\r\n", "\n")
        s = cfg.chunk_strategy
        parents = None
        if s == "fixed":
            pieces = fixed(text, cfg.chunk_size, cfg.chunk_overlap)
        elif s == "sentence":
            pieces = sentence(text, cfg.chunk_size, cfg.chunk_overlap)
        elif s == "semantic":
            pieces = semantic(text, cfg.chunk_size, cfg.semantic_threshold, embed_fn)
        elif s == "parent_child":
            parents = recursive(text, cfg.parent_chunk_size, 0)
            pieces, ptxt = [], []
            for p in parents:
                for c in recursive(p, cfg.chunk_size, cfg.chunk_overlap):
                    pieces.append(c)
                    ptxt.append(p)
            parents = ptxt
        else:
            pieces = recursive(text, cfg.chunk_size, cfg.chunk_overlap)
        for i, p in enumerate(pieces):
            chunks.append(Chunk(len(chunks), doc_id, p, i, parents[i] if parents else ""))
    return chunks
