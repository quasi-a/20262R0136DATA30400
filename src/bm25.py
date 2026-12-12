"""
bm25.py  (added in v02)
Lexical retrievers implemented with scipy sparse matrices.

The scoring formula is exactly BM25-Okapi (same as rank_bm25.BM25Okapi used in P4b):
    score(q, d) = sum_{t in q} qtf(t) * idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
    idf(t) = log(1 + (N - df + 0.5) / (df + 0.5))
but all documents are scored at once with one sparse matrix product, which is ~100x faster than
looping over documents with rank_bm25 (we have 40k long queries x 50k documents).
"""
import re
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer, ENGLISH_STOP_WORDS

_TOK = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def tokenize(text):
    """lowercase -> alphanumeric tokens -> remove English stopwords and 1-char tokens."""
    return [w for w in _TOK.findall(text.lower()) if w not in ENGLISH_STOP_WORDS and len(w) > 1]


def topk_rows(S, k):
    """Row-wise top-k of a dense score matrix. Returns (idx, scores) sorted descending."""
    k = min(k, S.shape[1])
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    sc = np.take_along_axis(S, idx, 1)
    order = np.argsort(-sc, axis=1)
    return np.take_along_axis(idx, order, 1), np.take_along_axis(sc, order, 1)


class SparseBM25:
    def __init__(self, k1=1.2, b=0.75, vectorizer=None):
        self.k1, self.b = k1, b
        self.cv = vectorizer   # share a vocabulary across fields if given

    def fit(self, docs):
        if self.cv is None:
            self.cv = CountVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None, dtype=np.float32)
            C = self.cv.fit_transform(docs)
        else:
            C = self.cv.transform(docs)
        C = sp.csr_matrix(C, dtype=np.float32)
        N = C.shape[0]
        df = np.bincount(C.indices, minlength=C.shape[1])
        self.idf = np.log(1.0 + (N - df + 0.5) / (df + 0.5)).astype(np.float32)
        dl = np.asarray(C.sum(1)).ravel()
        avgdl = max(dl[dl > 0].mean() if (dl > 0).any() else 1.0, 1e-6)
        rows = np.repeat(np.arange(N), np.diff(C.indptr))
        tf = C.data
        C.data = (tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl[rows] / avgdl))).astype(np.float32)
        self.W = sp.csr_matrix(C.multiply(self.idf[None, :]), dtype=np.float32)   # [N_docs, V]
        self.WT = self.W.T.tocsr()
        return self

    def query_matrix(self, queries):
        return sp.csr_matrix(self.cv.transform(queries), dtype=np.float32)   # raw query term counts

    def score(self, queries):
        """Dense score matrix [n_queries, N_docs] (use small batches)."""
        return (self.query_matrix(queries) @ self.WT).toarray()

    def search(self, queries, k=100, batch=250, verbose=True):
        from tqdm.auto import tqdm
        I, S = [], []
        it = range(0, len(queries), batch)
        for s in (tqdm(it, desc="BM25 search") if verbose else it):
            idx, sc = topk_rows(self.score(queries[s:s + batch]), k)
            I.append(idx.astype(np.int32)); S.append(sc.astype(np.float32))
        return np.concatenate(I), np.concatenate(S)

    def score_pairs(self, queries, cand_idx, batch=250):
        """BM25 score of each query against its own candidate list cand_idx [n, K]."""
        out = np.zeros(cand_idx.shape, np.float32)
        for s in range(0, len(queries), batch):
            Q = self.query_matrix(queries[s:s + batch])
            S = (Q @ self.WT).toarray()
            out[s:s + batch] = np.take_along_axis(S, cand_idx[s:s + batch], 1)
        return out


class TfidfRetriever:
    """TF-IDF + cosine similarity retriever (P4a)."""
    def __init__(self):
        self.vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                                   norm="l2", dtype=np.float32)

    def fit(self, docs):
        self.D = self.vec.fit_transform(docs)
        self.DT = self.D.T.tocsr()
        return self

    def search(self, queries, k=100, batch=500):
        I, S = [], []
        for s in range(0, len(queries), batch):
            sims = (self.vec.transform(queries[s:s + batch]) @ self.DT).toarray()
            idx, sc = topk_rows(sims, k)
            I.append(idx.astype(np.int32)); S.append(sc.astype(np.float32))
        return np.concatenate(I), np.concatenate(S)
