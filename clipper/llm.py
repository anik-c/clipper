"""Model-agnostic access to a language model that returns structured JSON.

A model is named as ``provider:model``, for example ``anthropic:claude-opus-5-5``,
``openai:<model>``, ``gemini:<model>`` or ``ollama:llama3.2``. The provider decides how
to reach it:

  * ``anthropic`` - the Anthropic SDK (Claude).
  * everything else - any server that speaks the OpenAI Chat Completions API: OpenAI
    itself, Google Gemini, OpenRouter, Groq, Mistral, DeepSeek, xAI, or a local Ollama /
    LM Studio / vLLM / llama.cpp server. ``openai`` with a custom base URL covers any
    other compatible endpoint.

Where it is set, in order: the ``--llm`` CLI flag / the web app's model field, then the
``CLIPPER_LLM`` environment variable, then the default (Claude).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import TypeVar

from pydantic import BaseModel, ValidationError

DEFAULT_LLM = "anthropic:claude-opus-5-5"

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """The model could not produce a usable answer."""


class LLMUnavailable(LLMError):
    """No credentials (or no SDK) for the chosen provider: callers may silently fall back."""


@dataclass(frozen=True)
class _Preset:
    base_url: str | None  # None: the SDK's default (api.openai.com)
    key_env: str | None   # None: a local server that needs no key


# Providers reached through the OpenAI-compatible Chat Completions API.
OPENAI_COMPATIBLE: dict[str, _Preset] = {
    "openai": _Preset(None, "OPENAI_API_KEY"),
    "gemini": _Preset("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
    "openrouter": _Preset("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "groq": _Preset("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "mistral": _Preset("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "deepseek": _Preset("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
    "xai": _Preset("https://api.x.ai/v1", "XAI_API_KEY"),
    "ollama": _Preset("http://localhost:11434/v1", None),
    "lmstudio": _Preset("http://localhost:1234/v1", None),
}
PROVIDERS = ("anthropic", *OPENAI_COMPATIBLE)


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    model: str
    base_url: str | None = None

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model}"


def parse_spec(spec: str | None = None, base_url: str | None = None) -> ModelSpec:
    """Turn ``provider:model`` into a ModelSpec. Splits on the first colon only, so
    Ollama tags such as ``ollama:llama3.2:3b`` keep theirs."""
    spec = (spec or os.environ.get("CLIPPER_LLM") or DEFAULT_LLM).strip()
    base_url = base_url or os.environ.get("CLIPPER_LLM_BASE_URL") or None
    provider, _, model = spec.partition(":")
    provider, model = provider.strip().lower(), model.strip()
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown model provider {provider!r}. Use one of: {', '.join(PROVIDERS)} "
                         f"(written as provider:model, e.g. openai:<model> or ollama:llama3.2).")
    if not model:
        if provider == "anthropic":
            model = DEFAULT_LLM.partition(":")[2]
        else:
            raise ValueError(f"Name the model too, e.g. {provider}:<model name>.")
    return ModelSpec(provider, model, base_url)


def complete_json(spec: ModelSpec, system: str, user: str, schema: type[T]) -> T:
    """One request, answer validated against ``schema``. Raises LLMError / LLMUnavailable."""
    if spec.provider == "anthropic":
        return _anthropic(spec, system, user, schema)
    return _openai_compatible(spec, system, user, schema)


# --------------------------------------------------------------------------- Anthropic

# Claude models that accept output_config.effort, and the server-side refusal fallback.
_EFFORT_MODELS = re.compile(r"claude-(fable|mythos|opus-5|opus-4-[5-9]|sonnet-5|sonnet-4-6|haiku-5)")
_FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}


def _anthropic(spec: ModelSpec, system: str, user: str, schema: type[T]) -> T:
    try:
        import anthropic
    except ImportError as err:
        raise LLMUnavailable("The anthropic package is not installed (pip install anthropic).") from err

    # Missing credentials surface as TypeError or CredentialsError, at construction or first call.
    no_credentials = (TypeError, getattr(anthropic, "CredentialsError", TypeError))
    try:
        client = anthropic.Anthropic(base_url=spec.base_url) if spec.base_url else anthropic.Anthropic()
    except no_credentials as err:
        raise LLMUnavailable("No Anthropic credentials found (set ANTHROPIC_API_KEY).") from err

    extra: dict = {}
    if _EFFORT_MODELS.match(spec.model):
        extra["output_config"] = {"effort": "medium"}
    if spec.model in _FALLBACK_MODELS:
        # If a safety classifier declines, the API retries on a fallback model.
        extra["betas"] = ["server-side-fallback-2026-07-01"]
        extra["fallbacks"] = "default"
    try:
        response = client.beta.messages.parse(
            model=spec.model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_format=schema,
            **extra,
        )
    except no_credentials as err:
        raise LLMUnavailable("No Anthropic credentials found (set ANTHROPIC_API_KEY).") from err
    except anthropic.AnthropicError as err:
        raise LLMError(str(err)) from err

    if response.stop_reason == "refusal":
        raise LLMError("The model declined to analyse this transcript.")
    if response.stop_reason == "max_tokens" or response.parsed_output is None:
        raise LLMError("The model's answer was cut off before it finished.")
    return response.parsed_output


# --------------------------------------------------------------------------- OpenAI-compatible


def _inline_refs(schema: dict) -> dict:
    """Resolve $ref/$defs and mark objects closed: some compatible servers handle neither."""
    defs = schema.get("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(defs[node["$ref"].rsplit("/", 1)[-1]])
            out = {k: walk(v) for k, v in node.items() if k not in ("$defs", "title")}
            if out.get("type") == "object":
                out["additionalProperties"] = False
                out["required"] = list(out.get("properties", {}))
            return out
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


def _extract_json(text: str) -> str:
    """Strip reasoning tags and code fences that local models sometimes wrap JSON in."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if start != -1 and end > start else text


def _openai_compatible(spec: ModelSpec, system: str, user: str, schema: type[T]) -> T:
    try:
        import openai
    except ImportError as err:
        raise LLMUnavailable("The openai package is not installed (pip install openai).") from err

    preset = OPENAI_COMPATIBLE[spec.provider]
    api_key = os.environ.get("CLIPPER_LLM_API_KEY") or (os.environ.get(preset.key_env) if preset.key_env else "local")
    if not api_key:
        raise LLMUnavailable(f"No API key for {spec.provider} (set {preset.key_env} or CLIPPER_LLM_API_KEY).")
    client = openai.OpenAI(api_key=api_key, base_url=spec.base_url or preset.base_url)

    json_schema = _inline_refs(schema.model_json_schema())
    # The schema is also spelled out in the prompt, for servers that only honour json_object.
    system = (f"{system}\n\nReply with a single JSON object and nothing else. It must match this "
              f"JSON schema:\n{json.dumps(json_schema)}")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    formats = [
        {"type": "json_schema", "json_schema": {"name": schema.__name__.strip("_") or "answer",
                                                "schema": json_schema, "strict": True}},
        {"type": "json_object"},
    ]
    response = None
    for i, response_format in enumerate(formats):
        try:
            response = client.chat.completions.create(model=spec.model, messages=messages,
                                                      response_format=response_format)
            break
        except openai.BadRequestError as err:  # server does not support this response format
            if i == len(formats) - 1:
                raise LLMError(str(err)) from err
        except openai.OpenAIError as err:
            raise LLMError(str(err)) from err

    choice = response.choices[0]
    if getattr(choice.message, "refusal", None):
        raise LLMError("The model declined to analyse this transcript.")
    if choice.finish_reason == "length":
        raise LLMError("The model's answer was cut off before it finished.")
    try:
        return schema.model_validate_json(_extract_json(choice.message.content or ""))
    except ValidationError as err:
        raise LLMError(f"The model's answer was not in the expected format ({err.error_count()} errors).") from err
