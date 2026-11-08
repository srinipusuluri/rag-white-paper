import math
from collections import Counter, defaultdict
import numpy as np
from .textutil import tokenize


class BM25:
    def __init__(self, texts):
        self.n = len(texts)
        self.postings = defaultdict(list)  # term -> [(doc, tf)]
        self.dl = np.zeros(self.n)
        for i, t in enumerate(texts):
            tf = Counter(tokenize(t))
            self.dl[i] = sum(tf.values())
            for term, c in tf.items():
                self.postings[term].append((i, c))
        self.avgdl = float(self.dl.mean()) if self.n else 0.0

    def idf(self, term):
        df = len(self.postings.get(term, ()))
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5)) if df else 0.0

    def scores(self, query, k1=1.5, b=0.75):
        s = np.zeros(self.n)
        for term in set(tokenize(query)):
            idf = self.idf(term)
            if not idf:
                continue
            for d, tf in self.postings[term]:
                norm = 1 - b + b * self.dl[d] / (self.avgdl or 1)
                s[d] += idf * tf * (k1 + 1) / (tf + k1 * norm)
        return s
