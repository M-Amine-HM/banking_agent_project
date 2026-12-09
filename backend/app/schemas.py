"""Pydantic v2 schemas shared by the agent, the API and the notebook."""

from __future__ import annotations

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Intent classifier
# --------------------------------------------------------------------------- #
class IntentScore(BaseModel):
    intent: str
    confidence: float = Field(ge=0.0, le=1.0)


class IntentPrediction(BaseModel):
    """Output of `IntentClassifier.predict`: best intent, its softmax probability, top-3."""

    intent: str
    confidence: float = Field(ge=0.0, le=1.0)
    top3: list[IntentScore]


class RetrievedDoc(BaseModel):
    """One FAQ document returned by the retriever; `id` is what the agent cites."""

    id: str
    title: str
    flow: str
    text: str
    vector_score: float  # cosine similarity (FAISS inner product on normalised vectors)
    rerank_score: float | None = None  # cross-encoder logit, when reranking is on
    rank: int


class ClassifierMeta(BaseModel):
    """Saved next to the exported model (`classifier_meta.json`)."""

    base_model: str
    max_length: int
    num_labels: int
    confidence_threshold: float = Field(ge=0.0, le=1.0)
    threshold_rule: str
    test_accuracy: float
    test_macro_f1: float
    trained_at: str
