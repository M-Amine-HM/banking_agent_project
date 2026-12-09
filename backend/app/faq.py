"""Load the Bank X FAQ documents (`backend/data/faq/*.md`).

Each file starts with a small YAML front matter block:

    ---
    id: FAQ-001
    title: "Duplicate card charges"
    flow: card_payment_problem
    ---

The `id` is what the agent cites in its answers. `rag.py` builds the search index
on top of these documents (Step 4).
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

_FRONT_MATTER = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.DOTALL)


class FaqDocument(BaseModel):
    id: str = Field(pattern=r"^FAQ-\d{3}$")
    title: str
    flow: str
    body: str
    path: str

    @property
    def n_words(self) -> int:
        return len(self.body.split())


def parse_faq_file(path: Path) -> FaqDocument:
    text = path.read_text(encoding="utf-8")
    match = _FRONT_MATTER.match(text)
    if not match:
        raise ValueError(f"{path.name}: missing front matter")
    meta = yaml.safe_load(match.group(1))
    return FaqDocument(**meta, body=match.group(2).strip(), path=path.name)


def load_faq_documents(faq_dir: Path) -> list[FaqDocument]:
    """All FAQ documents, sorted by ID. Raises on duplicate IDs."""
    docs = sorted((parse_faq_file(p) for p in faq_dir.glob("*.md")), key=lambda d: d.id)
    ids = [d.id for d in docs]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"duplicate FAQ ids: {sorted(duplicates)}")
    return docs
