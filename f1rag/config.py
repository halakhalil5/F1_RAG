"""Paths and settings. Secrets come from config.txt (git-ignored) or environment variables."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent   # repo root, whatever folder the command is run from
DATA_DIR = ROOT / "data"                 # Kaggle CSVs (same files as Milestones 1 and 2)
ARTIFACTS_DIR = ROOT / "artifacts"       # saved Milestone 1 model + metadata
LOG_DIR = ROOT / "logs"
EVAL_DIR = ROOT / "eval"
CONFIG_PATH = ROOT / "config.txt"

DATA_YEARS = (1950, 2024)                # seasons covered by the dataset / graph

DEFAULT_MODELS = [
    # provider:model - three families (SDAIA ALLaM, OpenAI gpt-oss, Alibaba Qwen) and sizes 7B-120B.
    # Groq retired its Llama chat models; these are the chat models the free tier serves (checked 2026-11).
    # Ordered best first (eval/results/llm_summary.md): the app shows the first two side by side.
    "groq:openai/gpt-oss-120b",
    "groq:qwen/qwen3.8-27b",
    "groq:openai/gpt-oss-20b",
    "groq:allam-2-7b",
]

PROVIDERS = {
    # name: (base_url, api-key setting)
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "ollama": ("http://localhost:11434/v1", None),   # None = no key needed (runs locally)
}


@lru_cache(maxsize=1)   # read once per process: restart the app after editing config.txt
def _file_settings() -> dict[str, str]:
    cfg: dict[str, str] = {}
    if CONFIG_PATH.exists():
        for line in CONFIG_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)       # first "=" only: a password may contain "="
            cfg[k.strip().upper()] = v.strip()
    return cfg


_NEO4J_KEYS = {"URI", "USERNAME", "PASSWORD", "DATABASE"}


def setting(key: str, default: str | None = None) -> str | None:
    """Environment variable first, then config.txt, then the default. Empty values count as missing.

    Neo4j keys (URI, USERNAME, PASSWORD, DATABASE) are overridden only by NEO4J_<KEY>: plain USERNAME is a
    Windows system variable (the login name) and must not replace the Neo4j user from config.txt."""
    if key.upper() in _NEO4J_KEYS:
        val = os.environ.get("NEO4J_" + key.upper()) or _file_settings().get(key.upper())
        return val if val else default
    val = os.environ.get(key) or _file_settings().get(key.upper())
    return val if val else default


def llm_models() -> list[str]:
    raw = setting("LLM_MODELS")
    return [m.strip() for m in raw.split(",") if m.strip()] if raw else list(DEFAULT_MODELS)


def intent_method() -> str:
    return (setting("INTENT_METHOD", "hybrid") or "hybrid").lower()
