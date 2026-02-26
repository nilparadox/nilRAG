from __future__ import annotations
import os
from typing import Dict, List, Tuple
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

from app.core.config import settings
from app.core.utils import read_json, write_json, ensure_dir

def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in text.replace("\n", " ").split() if t.strip()]

class NilRAGIndex:
    def __init__(self, corpus_dir: str):
        self.corpus_dir = corpus_dir
        self.embedder = SentenceTransformer(settings.embed_model)
        self.reranker = CrossEncoder(settings.rerank_model)

        self.chunks: List[Dict] = []
        self.chunk_texts: List[str] = []
        self.chunk_types: List[str] = []
        self.meta: Dict[str, Dict] = {}

        self.faiss_index = None
        self.embeddings = None

        self.bm25 = None
        self.bm25_corpus_tokens = None

    def load_chunks(self) -> None:
        path = os.path.join(self.corpus_dir, "chunks.json")
        obj = read_json(path)
        self.chunks = obj["chunks"]
        self.chunk_texts = [c["content"] for c in self.chunks]
        self.chunk_types = [c.get("content_type","unknown") for c in self.chunks]
        self.meta = {c["chunk_id"]: c for c in self.chunks}

    def build(self) -> Tuple[int, int]:
        self.load_chunks()
        ensure_dir(os.path.join(self.corpus_dir, "index"))

        X = self.embedder.encode(self.chunk_texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True)
        self.embeddings = X.astype("float32")

        dim = self.embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(self.embeddings)
        self.faiss_index = index

        faiss.write_index(index, os.path.join(self.corpus_dir, "index", "faiss.index"))
        np.save(os.path.join(self.corpus_dir, "index", "embeddings.npy"), self.embeddings)

        toks = [_tokenize(t) for t in self.chunk_texts]
        self.bm25_corpus_tokens = toks
        self.bm25 = BM25Okapi(toks)

        write_json(os.path.join(self.corpus_dir, "index", "meta.json"), {"n_chunks": len(self.chunks)})
        return 1, len(self.chunks)

    def load(self) -> None:
        self.load_chunks()
        idx_path = os.path.join(self.corpus_dir, "index", "faiss.index")
        emb_path = os.path.join(self.corpus_dir, "index", "embeddings.npy")
        self.faiss_index = faiss.read_index(idx_path)
        self.embeddings = np.load(emb_path).astype("float32")

        toks = [_tokenize(t) for t in self.chunk_texts]
        self.bm25_corpus_tokens = toks
        self.bm25 = BM25Okapi(toks)

    def _filter_indices(self, allowed_types: List[str]) -> np.ndarray:
        if not allowed_types:
            return np.arange(len(self.chunks), dtype=np.int64)
        mask = np.array([1 if (ct in allowed_types) else 0 for ct in self.chunk_types], dtype=np.int8)
        return np.where(mask == 1)[0].astype(np.int64)

    def retrieve(self, query: str, lock: str, k_vec: int, k_bm25: int) -> List[Tuple[int, float]]:
        allowed = []
        if lock == "L3_MATH":
            allowed = ["equation_dense","technical","narrative"]
        elif lock == "L4_FIGTABLE":
            allowed = ["figure_caption","table","technical","narrative"]
        elif lock == "L5_REFERENCES":
            allowed = ["references","narrative","technical"]
        elif lock == "L2_METHOD":
            allowed = ["technical","narrative","appendix"]
        elif lock == "L6_COMPARE":
            allowed = ["technical","narrative","references","appendix"]
        elif lock == "L1_CONCEPT":
            allowed = ["narrative","technical"]
        elif lock == "L0_MIXED":
            allowed = []

        idx_allowed = self._filter_indices(allowed)

        qv = self.embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
        D, I = self.faiss_index.search(qv, min(max(k_vec*3, 60), len(self.chunks)))
        vec_pairs = []
        allowed_set = set(idx_allowed.tolist()) if len(allowed) else None
        for ii, dd in zip(I[0], D[0]):
            if ii < 0:
                continue
            if allowed_set is None or ii in allowed_set:
                vec_pairs.append((int(ii), float(dd)))
            if len(vec_pairs) >= k_vec:
                break

        qtok = _tokenize(query)
        bm_scores = self.bm25.get_scores(qtok)
        cand = idx_allowed if len(allowed) else np.arange(len(self.chunks), dtype=np.int64)
        top_bm = sorted([(int(i), float(bm_scores[i])) for i in cand], key=lambda x: x[1], reverse=True)[:k_bm25]
        mx = max([s for _, s in top_bm], default=1.0) or 1.0
        top_bm_norm = [(i, s/mx) for i, s in top_bm]

        merged: Dict[int, float] = {}
        for i, s in vec_pairs:
            merged[i] = merged.get(i, 0.0) + settings.w_vec * s
        for i, s in top_bm_norm:
            merged[i] = merged.get(i, 0.0) + settings.w_bm25 * s

        out = sorted(merged.items(), key=lambda x: x[1], reverse=True)[: max(k_vec, k_bm25)]
        return [(i, float(s)) for i, s in out]

    def rerank(self, query: str, candidates: List[Tuple[int, float]], top_n: int) -> List[Tuple[int, float]]:
        if not candidates:
            return []
        pairs = [(query, self.chunk_texts[i]) for i, _ in candidates]
        scores = self.reranker.predict(pairs)
        scored = [(candidates[j][0], float(scores[j])) for j in range(len(candidates))]
        return sorted(scored, key=lambda x: x[1], reverse=True)[:top_n]
