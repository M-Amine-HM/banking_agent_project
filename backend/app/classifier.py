"""Intent classifier: the fine-tuned DistilBERT exported by the notebook (Step 2).

    clf = get_classifier()
    clf.predict("I was charged twice for my coffee")
    -> IntentPrediction(intent="transaction_charged_twice", confidence=0.98, top3=[...])

The confidence is the softmax probability of the best intent. The agent compares it
with `clf.threshold` (chosen on the validation set) to decide whether to escalate.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .schemas import ClassifierMeta, IntentPrediction, IntentScore
from .settings import get_settings

META_FILE = "classifier_meta.json"


class IntentClassifier:
    def __init__(
        self,
        model_dir: Path,
        device: str | None = None,
        max_length: int | None = None,
        require_meta: bool = True,
    ) -> None:
        """`require_meta=False` is only for the notebook, which computes validation
        probabilities *before* the threshold (and so `classifier_meta.json`) exists."""
        model_dir = Path(model_dir)
        if not (model_dir / "config.json").exists():
            raise FileNotFoundError(f"No exported model in {model_dir}. Run Step 2 of the notebook first.")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()
        self.labels: list[str] = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        settings = get_settings().classifier
        meta_path = model_dir / META_FILE
        if meta_path.exists():
            self.meta: ClassifierMeta | None = ClassifierMeta.model_validate_json(meta_path.read_text(encoding="utf-8"))
        elif require_meta:
            raise FileNotFoundError(f"{meta_path} is missing. Run Step 2 of the notebook first.")
        else:
            self.meta = None
        self.max_length = max_length or (self.meta.max_length if self.meta else settings.max_length)
        # A value in settings.yaml overrides the threshold chosen in the notebook.
        exported = self.meta.confidence_threshold if self.meta else None
        self.threshold: float | None = (
            settings.confidence_threshold if settings.confidence_threshold is not None else exported)

    @torch.inference_mode()
    def predict_proba(self, texts: list[str], batch_size: int = 64) -> torch.Tensor:
        """Softmax probabilities, shape (len(texts), num_labels), on CPU."""
        out = []
        for start in range(0, len(texts), batch_size):
            enc = self.tokenizer(texts[start:start + batch_size], truncation=True, max_length=self.max_length,
                                 padding=True, return_tensors="pt").to(self.device)
            out.append(torch.softmax(self.model(**enc).logits.float(), dim=-1).cpu())
        return torch.cat(out) if out else torch.empty(0, len(self.labels))

    def predict_batch(self, texts: list[str], batch_size: int = 64, top_k: int = 3) -> list[IntentPrediction]:
        probs = self.predict_proba(texts, batch_size)
        values, indices = probs.topk(top_k, dim=-1)
        return [
            IntentPrediction(
                intent=self.labels[int(idx[0])],
                confidence=float(val[0]),
                top3=[IntentScore(intent=self.labels[int(i)], confidence=float(v)) for v, i in zip(val, idx)],
            )
            for val, idx in zip(values, indices)
        ]

    def predict(self, text: str) -> IntentPrediction:
        return self.predict_batch([text])[0]


@lru_cache
def get_classifier() -> IntentClassifier:
    """Process-wide singleton (the API loads the model once at startup)."""
    return IntentClassifier(get_settings().classifier.model_dir)
