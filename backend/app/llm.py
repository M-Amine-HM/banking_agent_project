"""The ONLY module that talks to the LLM provider (Google Gemini, via `google-genai`).

Everything else in the project calls `call_llm()`. To switch provider (Groq, OpenAI,
a local model...), rewrite this file and keep the same signature and return type.

`call_llm` covers both uses in the project:
- a single prompt, optionally constrained to a JSON schema (classification, drafting, judging);
- a conversation with **tool calling**: pass `ChatMessage`s and tool declarations
  (name, description, JSON schema of the arguments); the response lists the tool calls
  the model wants. The caller runs them and sends the results back as `tool` messages.
  The model never runs anything itself.

The API key is read from the environment variable named in `settings.yaml`
(`GEMINI_API_KEY`): from `.env` locally, from Kaggle Secrets on Kaggle.
"""

from __future__ import annotations

import os
import time
from functools import lru_cache
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from .settings import BACKEND_DIR, get_settings

RETRY_DELAYS_S = (10, 30, 60)  # waits between attempts on rate-limit / server errors


class LLMError(RuntimeError):
    pass


class LLMUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0  # visible answer
    thinking_tokens: int = 0  # billed as output tokens


class ToolCallRequest(BaseModel):
    """A tool call proposed by the model (not executed)."""

    id: str | None = None
    name: str
    args: dict[str, Any] = {}


class ChatMessage(BaseModel):
    """Provider-neutral conversation turn.

    - user: `text`
    - assistant: `text` and/or `tool_calls`; `provider_content` keeps the provider's own
      object (Gemini needs it sent back unchanged, it carries the thought signatures)
    - tool: the result of one call: `tool_call_id`, `tool_name`, `tool_result`
    """

    role: Literal["user", "assistant", "tool"]
    text: str | None = None
    tool_calls: list[ToolCallRequest] = []
    tool_call_id: str | None = None
    tool_name: str | None = None
    tool_result: dict[str, Any] | None = None
    provider_content: Any = Field(default=None, exclude=True)


class LLMResponse(BaseModel):
    text: str
    model: str
    latency_s: float
    usage: LLMUsage
    cost_usd: float  # estimated from the prices in settings.yaml
    tool_calls: list[ToolCallRequest] = []
    provider_content: Any = Field(default=None, exclude=True)

    def as_message(self) -> ChatMessage:
        """The model's turn, to append to the conversation before sending tool results."""
        return ChatMessage(role="assistant", text=self.text or None, tool_calls=self.tool_calls,
                           provider_content=self.provider_content)


@lru_cache
def _client() -> Any:
    from google import genai

    cfg = get_settings().llm
    if not os.environ.get(cfg.api_key_env):
        load_dotenv(BACKEND_DIR.parent / ".env")
    key = os.environ.get(cfg.api_key_env)
    if not key:
        raise LLMError(f"{cfg.api_key_env} is not set (add it to .env or Kaggle Secrets).")
    return genai.Client(api_key=key)


def estimate_cost(usage: LLMUsage) -> float:
    price = get_settings().llm.price_usd_per_million_tokens
    return (usage.input_tokens * price.input + (usage.output_tokens + usage.thinking_tokens) * price.output) / 1e6


def _to_gemini_contents(messages: list[ChatMessage]) -> list[Any]:
    from google.genai import types

    contents: list[Any] = []
    for m in messages:
        if m.role == "user":
            contents.append(types.Content(role="user", parts=[types.Part(text=m.text or "")]))
        elif m.role == "assistant":
            if m.provider_content is not None:
                contents.append(m.provider_content)
            else:
                parts = [types.Part(text=m.text)] if m.text else []
                parts += [types.Part(function_call=types.FunctionCall(id=c.id, name=c.name, args=c.args))
                          for c in m.tool_calls]
                contents.append(types.Content(role="model", parts=parts))
        else:  # tool result; consecutive results go in one turn (parallel calls)
            part = types.Part(function_response=types.FunctionResponse(
                id=m.tool_call_id, name=m.tool_name, response=m.tool_result or {}))
            last = contents[-1] if contents else None
            if last is not None and last.role == "user" and last.parts and last.parts[0].function_response:
                last.parts.append(part)
            else:
                contents.append(types.Content(role="user", parts=[part]))
    return contents


def call_llm(
    prompt: str | list[ChatMessage],
    *,
    system: str | None = None,
    json_schema: dict[str, Any] | None = None,
    tools: list[dict[str, Any]] | None = None,
    temperature: float | None = None,
    max_output_tokens: int | None = None,
) -> LLMResponse:
    """Send a prompt (or a conversation) and return the model's reply.

    - `json_schema`: plain JSON Schema; the text reply is constrained to follow it.
    - `tools`: declarations `{"name", "description", "parameters": <JSON schema>}`; the reply's
      `tool_calls` lists the calls the model asks for (none when it answers in text).
    Rate-limit (429) and server (5xx) errors are retried with increasing waits.
    """
    from google.genai import errors, types

    cfg = get_settings().llm
    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=cfg.temperature if temperature is None else temperature,
        max_output_tokens=max_output_tokens,
        thinking_config=types.ThinkingConfig(thinking_level=cfg.thinking_level) if cfg.thinking_level else None,
        response_mime_type="application/json" if json_schema else None,
        response_json_schema=json_schema,
        tools=[types.Tool(function_declarations=[
            types.FunctionDeclaration(name=t["name"], description=t["description"],
                                      parameters_json_schema=t["parameters"]) for t in tools])] if tools else None,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True) if tools else None,
    )
    contents = prompt if isinstance(prompt, str) else _to_gemini_contents(prompt)

    for attempt in range(len(RETRY_DELAYS_S) + 1):
        start = time.perf_counter()
        try:
            resp = _client().models.generate_content(model=cfg.model, contents=contents, config=config)
            break
        except (errors.ClientError, errors.ServerError) as exc:
            retryable = getattr(exc, "code", None) in (429, 500, 502, 503, 504)
            if not retryable or attempt == len(RETRY_DELAYS_S):
                raise LLMError(f"Gemini call failed: {exc}") from exc
            time.sleep(RETRY_DELAYS_S[attempt])
    latency = time.perf_counter() - start

    meta = resp.usage_metadata
    usage = LLMUsage(
        input_tokens=(meta.prompt_token_count or 0) if meta else 0,
        output_tokens=(meta.candidates_token_count or 0) if meta else 0,
        thinking_tokens=(meta.thoughts_token_count or 0) if meta else 0,
    )
    candidates = getattr(resp, "candidates", None)
    if candidates and candidates[0].content is not None:
        content = candidates[0].content
        parts = content.parts or []
        # Only visible text: thought summaries (part.thought) are not part of the answer.
        text = "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False))
        calls = [ToolCallRequest(id=p.function_call.id, name=p.function_call.name,
                                 args=dict(p.function_call.args or {}))
                 for p in parts if getattr(p, "function_call", None)]
    else:  # simple responses (and the offline test doubles)
        content, text, calls = None, resp.text or "", []
    return LLMResponse(text=text, model=cfg.model, latency_s=round(latency, 3), usage=usage,
                       cost_usd=estimate_cost(usage), tool_calls=calls, provider_content=content)
