"""Tests for app.rag (needs the embedding model; downloaded once by sentence-transformers)."""

from __future__ import annotations

import pytest

from app.faq import load_faq_documents
from app.rag import FaqRetriever, faq_fingerprint
from app.settings import get_settings


@pytest.fixture(scope="module")
def docs():
    return load_faq_documents(get_settings().faq_dir)


@pytest.fixture(scope="module")
def retriever(docs):
    return FaqRetriever.build(docs, get_settings().rag.embedding_model, reranker_model=None, device="cpu")


@pytest.mark.parametrize("question, expected", [
    ("someone stole my card", "FAQ-006"),
    ("I was charged twice for the same coffee", "FAQ-001"),
    ("how long does a SEPA transfer take", "FAQ-010"),
    ("I want a refund", "FAQ-022"),
])
def test_expected_document_in_top3(retriever, question: str, expected: str) -> None:
    ids = [d.id for d in retriever.search(question, top_k=3, rerank=False)]
    assert expected in ids


def test_results_are_ranked_and_citable(retriever) -> None:
    results = retriever.search("ATM fee", top_k=3, rerank=False)
    assert [r.rank for r in results] == [1, 2, 3]
    assert all(r.id.startswith("FAQ-") and r.text for r in results)
    scores = [r.vector_score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_save_and_load_roundtrip(retriever, tmp_path) -> None:
    retriever.save(tmp_path)
    loaded = FaqRetriever.load(tmp_path, reranker_model=None, device="cpu")
    q = "my transfer has not arrived"
    assert [d.id for d in loaded.search(q, rerank=False)] == [d.id for d in retriever.search(q, rerank=False)]


def test_fingerprint_changes_when_a_document_changes(docs) -> None:
    edited = [docs[0].model_copy(update={"body": docs[0].body + " Extra sentence."}), *docs[1:]]
    assert faq_fingerprint(edited) != faq_fingerprint(docs)
