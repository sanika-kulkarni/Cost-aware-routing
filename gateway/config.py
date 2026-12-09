"""Builds the deployment list from whatever keys are present in the environment (.env).

Ordering inside a tier = (priority, recent latency): free/cheap providers first (Groq=0, Gemini=1, Azure=2),
and among deployments with the same priority (e.g. several Groq keys) the fastest recently-observed wins.
Model ids must exist on YOUR key (GET https://api.groq.com/openai/v1/models); Groq retires models over time.
Prices are APPROXIMATE (and fixed per tier here - update them if you change the model env vars) public list prices (USD / 1M tokens), used only for the notional-savings stat - edit as needed.
"""
from __future__ import annotations

import os

from .providers import (GEMINI_URL, GROQ_URL, AzureOpenAIProvider, MockProvider, OpenAICompatProvider)
from .router import Deployment


def _groq_keys() -> list[str]:
    keys = [os.getenv("GROQ_API_KEY", "")] + [os.getenv(f"GROQ_API_KEY_{i}", "") for i in range(2, 10)]
    return [k.strip() for k in keys if k and k.strip()]


def real_providers_configured() -> bool:
    return bool(_groq_keys() or os.getenv("GEMINI_API_KEY") or
                (os.getenv("AZURE_OPENAI_API_KEY") and os.getenv("AZURE_OPENAI_ENDPOINT")))


def build_mock_deployments() -> list[Deployment]:
    return [
        Deployment("small-a", "small", MockProvider("mock-small-a", 0.03), "mini-a", 0.15, 0.60),
        Deployment("small-b", "small", MockProvider("mock-small-b", 0.04), "mini-b", 0.20, 0.80),
        Deployment("large-a", "large", MockProvider("mock-large-a", 0.15), "big-a", 5.00, 15.00),
        Deployment("large-b", "large", MockProvider("mock-large-b", 0.18), "big-b", 6.00, 18.00),
    ]


def build_deployments() -> list[Deployment]:
    if os.getenv("GATEWAY_PROVIDER", "auto").lower() == "mock" or not real_providers_configured():
        return build_mock_deployments()

    deps: list[Deployment] = []
    small_m = os.getenv("GROQ_SMALL_MODEL", "openai/gpt-oss-20b")
    large_m = os.getenv("GROQ_LARGE_MODEL", "openai/gpt-oss-120b")
    for i, key in enumerate(_groq_keys(), 1):
        p = OpenAICompatProvider(f"groq-key{i}", GROQ_URL, key)
        deps.append(Deployment(f"groq-small-k{i}", "small", p, small_m, 0.075, 0.30, priority=0))
        deps.append(Deployment(f"groq-large-k{i}", "large", p, large_m, 0.15, 0.60, priority=0))

    if os.getenv("GEMINI_API_KEY"):
        p = OpenAICompatProvider("gemini", GEMINI_URL, os.environ["GEMINI_API_KEY"])
        deps.append(Deployment("gemini-small", "small", p, os.getenv("GEMINI_SMALL_MODEL", "gemini-2.5-flash-lite"), 0.10, 0.40, priority=1))
        deps.append(Deployment("gemini-large", "large", p, os.getenv("GEMINI_LARGE_MODEL", "gemini-2.5-flash"), 0.30, 2.50, priority=1))

    if os.getenv("AZURE_OPENAI_API_KEY") and os.getenv("AZURE_OPENAI_ENDPOINT") and os.getenv("AZURE_OPENAI_DEPLOYMENT"):
        p = AzureOpenAIProvider("azure-openai", os.environ["AZURE_OPENAI_ENDPOINT"], os.environ["AZURE_OPENAI_API_KEY"],
                                os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"))
        deps.append(Deployment("azure-large", "large", p, os.environ["AZURE_OPENAI_DEPLOYMENT"], 0.25, 2.00, priority=2))

    return deps
