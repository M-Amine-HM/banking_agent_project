"""Retrieval over the Bank X FAQ documents (RAG).

Two stages:
1. **Dense retrieval**: each FAQ document (title + body) is embedded once with a
   sentence-transformers model, and the vectors go into a FAISS inner-product index.
   Vectors are L2-normalised, so the inner product is the cosine similarity. The query
   is embedded the same way (with the model's query instruction) and the
   `candidates` nearest documents are returned.
2. **Reranking** (optional, off by default, see `rag.rerank` in settings.yaml): a CrossEncoder reads each (query, document) pair together
   and re-scores the candidates. It is slower but more precise than comparing two
   independent vectors.

One vector per document: the FAQ documents are short (< 200 words) and each covers
one topic, so splitting them into chunks would not help, and citations are per document.

The index is saved to `models/faq_index/` with a fingerprint of the FAQ files, so the
backend can tell when the documents changed and the index must be rebuilt.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
from pydantic import BaseModel

from .faq import FaqDocument, load_faq_documents
from .schemas import RetrievedDoc
from .settings import get_settings

INDEX_FILE, DOCS_FILE, META_FILE = "index.faiss", "docs.json", "meta.json"


class IndexMeta(BaseModel):
    embedding_model: str
    dimension: int
    n_documents: int
    faq_fingerprint: str
    built_at: str


def faq_fingerprint(docs: list[FaqDocument]) -> str:
    """Hash of every document's id, title and body: changes whenever a FAQ file changes."""
    h = hashlib.sha256()
    for d in docs:
        h.update(f"{d.id}\x00{d.title}\x00{d.body}\x00".encode())
    return h.hexdigest()[:16]


def _doc_text(doc: FaqDocument) -> str:
    return f"{doc.title}\n{doc.body}"


class FaqRetriever:
    def __init__(self, docs: list[FaqDocument], index: faiss.Index, meta: IndexMeta,
                 reranker_model: str | None = None, device: str | None = None) -> None:
        from sentence_transformers import CrossEncoder, SentenceTransformer

        cfg = get_settings().rag
        self.docs, self.index, self.meta = docs, index, meta
        self.query_prefix = cfg.query_prefix
        self.embedder = SentenceTransformer(meta.embedding_model, device=device)
        self.reranker = CrossEncoder(reranker_model, device=device) if reranker_model else None

    # -- building / persistence ---------------------------------------------
    @classmethod
    def build(cls, docs: list[FaqDocument], embedding_model: str, reranker_model: str | None = None,
              device: str | None = None) -> "FaqRetriever":
        from sentence_transformers import SentenceTransformer

        embedder = SentenceTransformer(embedding_model, device=device)
        vectors = embedder.encode([_doc_text(d) for d in docs], normalize_embeddings=True,
                                  convert_to_numpy=True).astype(np.float32)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        meta = IndexMeta(embedding_model=embedding_model, dimension=int(vectors.shape[1]), n_documents=len(docs),
                         faq_fingerprint=faq_fingerprint(docs),
                         built_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        return cls(docs, index, meta, reranker_model, device)

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_dir / INDEX_FILE))
        (index_dir / DOCS_FILE).write_text(json.dumps([d.model_dump() for d in self.docs], indent=2),
                                           encoding="utf-8")
        (index_dir / META_FILE).write_text(self.meta.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, index_dir: Path, reranker_model: str | None = None, device: str | None = None) -> "FaqRetriever":
        docs = [FaqDocument(**d) for d in json.loads((index_dir / DOCS_FILE).read_text(encoding="utf-8"))]
        meta = IndexMeta.model_validate_json((index_dir / META_FILE).read_text(encoding="utf-8"))
        return cls(docs, faiss.read_index(str(index_dir / INDEX_FILE)), meta, reranker_model, device)

    def set_reranker(self, reranker_model: str | None, device: str | None = None) -> None:
        """Swap (or remove) the cross-encoder, e.g. to compare rerankers in the notebook."""
        from sentence_transformers import CrossEncoder

        self.reranker = CrossEncoder(reranker_model, device=device) if reranker_model else None

    # -- search ---------------------------------------------------------------
    def search(self, query: str, top_k: int | None = None, rerank: bool | None = None,
               candidates: int | None = None) -> list[RetrievedDoc]:
        """Top documents for a query. With `rerank`, the FAISS candidates are re-scored
        by the cross-encoder and re-ordered; otherwise the FAISS order is kept.
        `rerank=None` uses the `rag.rerank` setting."""
        cfg = get_settings().rag
        top_k = top_k or cfg.top_k
        rerank = cfg.rerank if rerank is None else rerank
        n_cand = min(len(self.docs), max(top_k, candidates or cfg.candidates))
        q = self.embedder.encode([self.query_prefix + query], normalize_embeddings=True,
                                 convert_to_numpy=True).astype(np.float32)
        scores, idx = self.index.search(q, n_cand)
        hits = [(self.docs[i], float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]

        rerank_scores: list[float | None] = [None] * len(hits)
        if rerank and self.reranker is not None:
            rerank_scores = [float(s) for s in self.reranker.predict([(query, _doc_text(d)) for d, _ in hits])]
            order = np.argsort(rerank_scores)[::-1]
            hits = [hits[i] for i in order]
            rerank_scores = [rerank_scores[i] for i in order]

        return [
            RetrievedDoc(id=d.id, title=d.title, flow=d.flow, text=d.body, vector_score=round(vs, 4),
                         rerank_score=None if rs is None else round(rs, 4), rank=r + 1)
            for r, ((d, vs), rs) in enumerate(zip(hits[:top_k], rerank_scores[:top_k]))
        ]


def build_index(save: bool = True, device: str | None = None) -> FaqRetriever:
    """Build the index from `data/faq/` with the models in settings.yaml (and save it)."""
    settings = get_settings()
    cfg = settings.rag
    retriever = FaqRetriever.build(load_faq_documents(settings.faq_dir), cfg.embedding_model,
                                   cfg.reranker_model, device)
    if save:
        retriever.save(cfg.index_dir)
    return retriever


@lru_cache
def get_retriever() -> FaqRetriever:
    """Process-wide retriever. Loads the saved index; rebuilds it if missing or stale
    (FAQ files changed since it was built, or another embedding model is configured)."""
    settings = get_settings()
    cfg = settings.rag
    meta_path = cfg.index_dir / META_FILE
    if meta_path.exists():
        meta = IndexMeta.model_validate_json(meta_path.read_text(encoding="utf-8"))
        current = faq_fingerprint(load_faq_documents(settings.faq_dir))
        if meta.faq_fingerprint == current and meta.embedding_model == cfg.embedding_model:
            # The cross-encoder is only loaded when reranking is switched on.
            return FaqRetriever.load(cfg.index_dir, cfg.reranker_model if cfg.rerank else None)
    return build_index(save=True)
