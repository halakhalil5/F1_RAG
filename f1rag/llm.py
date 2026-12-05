"""
Member 3 - model access. One OpenAI-compatible client for every provider (Groq, OpenRouter, Ollama).
Model ids are "provider:model", e.g. "groq:llama-3.3-70b-versatile". Keys come from config.txt / env.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from functools import lru_cache

from .config import PROVIDERS, setting


@dataclass
class LLMReply:
    text: str
    latency_s: float
    tokens_in: int
    tokens_out: int


class LLMError(RuntimeError):
    pass


def split_id(model_id: str) -> tuple[str, str]:
    provider, _, name = model_id.partition(":")     # first ":" only: model names contain "/" (openai/gpt-oss-120b)
    if provider not in PROVIDERS:
        raise LLMError(f"unknown provider {provider!r}")
    return provider, name


def has_key(model_id: str) -> bool:
    try:
        provider, _ = split_id(model_id)
    except LLMError:
        return False
    key_name = PROVIDERS[provider][1]
    return key_name is None or bool(setting(key_name))


@lru_cache(maxsize=8)   # one client per provider, reused across calls
def _client(provider: str):
    from openai import OpenAI
    base_url, key_name = PROVIDERS[provider]
    key = setting(key_name) if key_name else "ollama"   # Ollama ignores the key, but the SDK needs a non-empty one
    if not key:
        raise LLMError(f"missing API key {key_name}")
    # max_retries: the SDK itself retries brief failures (network, rate limit) before raising
    return OpenAI(base_url=base_url, api_key=key, timeout=60, max_retries=2)


_THINK = re.compile(r"<think>.*?</think>", re.S)   # reasoning models (e.g. Qwen) may put their reasoning first


# temperature 0: answers are as repeatable as possible, so model comparisons and reruns are fair
def chat(model_id: str, system: str, user: str, max_tokens: int = 700, temperature: float = 0.0) -> LLMReply:
    provider, name = split_id(model_id)
    kwargs = {}
    if "gpt-oss" in name:
        kwargs["reasoning_effort"] = "low"          # as in the course labs
    t0 = time.perf_counter()
    try:
        resp = _client(provider).chat.completions.create(
            model=name, temperature=temperature, max_tokens=max_tokens,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **kwargs)
    except LLMError:            # missing key from _client: keep its message as is
        raise
    except Exception as e:      # network, auth, rate limit, unknown model ...
        raise LLMError(f"{type(e).__name__}: {e}") from e
    latency = time.perf_counter() - t0
    text = _THINK.sub("", resp.choices[0].message.content or "").strip()
    usage = getattr(resp, "usage", None)           # some providers omit usage -> counts become 0
    return LLMReply(text=text, latency_s=round(latency, 3),
                    tokens_in=getattr(usage, "prompt_tokens", 0) or 0,
                    tokens_out=getattr(usage, "completion_tokens", 0) or 0)
