"""Typed access to the YAML configuration in `app/config/`.

`settings.yaml` holds global settings (paths, seed, model options) and
`intent_routing.yaml` maps Banking77 intents to the flows the agent handles.
Both are validated with Pydantic v2 so a typo fails loudly at startup.
"""

from __future__ import annotations

import os
from datetime import date, datetime, time
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

APP_DIR = Path(__file__).resolve().parent
BACKEND_DIR = APP_DIR.parent
CONFIG_DIR = APP_DIR / "config"

ESCALATE_FLOW = "escalate_to_human"


# --------------------------------------------------------------------------- #
# settings.yaml
# --------------------------------------------------------------------------- #
class SyntheticBankSettings(BaseModel):
    n_customers: int = Field(100, gt=0)
    n_transactions_target: int = Field(3000, gt=0)
    history_days: int = Field(90, gt=0)


class ClassifierSettings(BaseModel):
    base_model: str = "distilbert-base-uncased"
    model_dir: Path = Path("models/intent_classifier")
    max_length: int = Field(64, gt=0)
    confidence_threshold: float | None = Field(None, ge=0.0, le=1.0)  # None = use exported value


class TokenPrices(BaseModel):
    input: float = Field(ge=0.0)  # USD per million input tokens
    output: float = Field(ge=0.0)  # USD per million output (and thinking) tokens


class LLMSettings(BaseModel):
    provider: str = "gemini"
    model: str = "gemini-3.5-flash-lite"
    api_key_env: str = "GEMINI_API_KEY"
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    thinking_level: str | None = "low"
    price_usd_per_million_tokens: TokenPrices = TokenPrices(input=0.30, output=2.50)


class RagSettings(BaseModel):
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    query_prefix: str = ""
    reranker_model: str | None = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank: bool = False
    index_dir: Path = Path("models/faq_index")
    candidates: int = Field(10, gt=0)
    top_k: int = Field(3, gt=0)


class AgentSettings(BaseModel):
    max_tool_rounds: int = Field(4, ge=1, le=10)
    reviewer_default: str = "support-agent"


class Settings(BaseModel):
    seed: int = 42
    reference_date: date
    database_path: Path
    faq_dir: Path
    models_dir: Path
    reports_dir: Path
    traces_dir: Path = Path("data/traces")
    checkpoint_path: Path = Path("data/checkpoints.db")
    synthetic_bank: SyntheticBankSettings = SyntheticBankSettings()
    classifier: ClassifierSettings = ClassifierSettings()
    llm: LLMSettings = LLMSettings()
    rag: RagSettings = RagSettings()
    agent: AgentSettings = AgentSettings()

    @model_validator(mode="after")
    def _resolve_paths(self) -> "Settings":
        """Make every relative path absolute, relative to `backend/`."""
        for name in ("database_path", "faq_dir", "models_dir", "reports_dir", "traces_dir", "checkpoint_path"):
            path: Path = getattr(self, name)
            if not path.is_absolute():
                setattr(self, name, (BACKEND_DIR / path).resolve())
        for section in (self.classifier, self.rag):
            name = "model_dir" if section is self.classifier else "index_dir"
            path = getattr(section, name)
            if not path.is_absolute():
                setattr(section, name, (BACKEND_DIR / path).resolve())
        return self

    @property
    def reference_now(self) -> datetime:
        """"Now" in the synthetic bank: noon on the reference date. The seed generator and the
        tools both use it, so "overdue" and "last 30 days" mean the same thing on every run."""
        return datetime.combine(self.reference_date, time(12, 0))

    @property
    def database_url(self) -> str:
        """SQLAlchemy URL. `DATABASE_URL` in the environment wins (e.g. PostgreSQL)."""
        return os.environ.get("DATABASE_URL") or f"sqlite:///{self.database_path.as_posix()}"


@lru_cache
def get_settings() -> Settings:
    with open(CONFIG_DIR / "settings.yaml", encoding="utf-8") as f:
        return Settings.model_validate(yaml.safe_load(f))


# --------------------------------------------------------------------------- #
# intent_routing.yaml
# --------------------------------------------------------------------------- #
class FlowConfig(BaseModel):
    description: str
    tools: list[str]
    sensitive_tools: list[str] = []

    @model_validator(mode="after")
    def _sensitive_subset(self) -> "FlowConfig":
        unknown = set(self.sensitive_tools) - set(self.tools)
        if unknown:
            raise ValueError(f"sensitive_tools not in tools: {sorted(unknown)}")
        return self


class IntentRoute(BaseModel):
    flow: str
    sensitive: bool = False


class IntentRouting(BaseModel):
    default_flow: str = ESCALATE_FLOW
    flows: dict[str, FlowConfig]
    intents: dict[str, IntentRoute]

    @model_validator(mode="after")
    def _flows_exist(self) -> "IntentRouting":
        for intent, route in self.intents.items():
            if route.flow not in self.flows:
                raise ValueError(f"intent '{intent}' points to unknown flow '{route.flow}'")
        return self

    def route(self, intent: str) -> IntentRoute:
        """Flow for an intent; unknown / unhandled intents go to the default flow."""
        return self.intents.get(intent, IntentRoute(flow=self.default_flow, sensitive=False))

    def check_labels(self, labels: list[str]) -> None:
        """Raise if the routing file mentions an intent that is not a real Banking77 label."""
        unknown = set(self.intents) - set(labels)
        if unknown:
            raise ValueError(f"unknown intents in intent_routing.yaml: {sorted(unknown)}")


@lru_cache
def get_intent_routing() -> IntentRouting:
    with open(CONFIG_DIR / "intent_routing.yaml", encoding="utf-8") as f:
        return IntentRouting.model_validate(yaml.safe_load(f))
