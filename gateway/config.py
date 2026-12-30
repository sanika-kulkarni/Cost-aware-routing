"""Builds the deployment list from whatever keys are present in the environment (.env).

Ordering inside a tier = (priority, recent latency): free/cheap providers first (Groq=0, Gemini=1, Azure=2),
and among deployments with the same priority (e.g. several Groq keys) the fastest recently-observed wins.
Model ids must exist on YOUR key (GET https://api.groq.com/openai/v1/models); Groq retires models over time.
Prices are APPROXIMATE (and fixed per tier here - update them if you change the model env vars) public list prices (USD / 1M tokens), used only for the notional-savings stat - edit as needed.
"""
from __future__ import annotations

from .models import Tier
from .providers import GEMINI_URL, GROQ_URL, AzureOpenAIProvider, MockProvider, OpenAICompatProvider
from .router import Deployment
from .settings import Settings


def real_providers_configured(settings: Settings | None = None) -> bool:
    return (settings or Settings.from_env()).real_providers_configured


def build_mock_deployments() -> list[Deployment]:
    return [
        Deployment("small-a", Tier.SMALL, MockProvider("mock-small-a", 0.03), "mini-a", 0.15, 0.60),
        Deployment("small-b", Tier.SMALL, MockProvider("mock-small-b", 0.04), "mini-b", 0.20, 0.80),
        Deployment("large-a", Tier.LARGE, MockProvider("mock-large-a", 0.15), "big-a", 5.00, 15.00),
        Deployment("large-b", Tier.LARGE, MockProvider("mock-large-b", 0.18), "big-b", 6.00, 18.00),
    ]


def build_deployments(settings: Settings | None = None) -> list[Deployment]:
    cfg = settings or Settings.from_env()
    if cfg.gateway_provider == "mock" or not cfg.real_providers_configured:
        return build_mock_deployments()

    deps: list[Deployment] = []
    for i, key in enumerate(cfg.groq_keys, 1):
        p = OpenAICompatProvider(f"groq-key{i}", GROQ_URL, key)
        deps.append(Deployment(f"groq-small-k{i}", Tier.SMALL, p, cfg.groq_small_model, 0.075, 0.30, priority=0))
        deps.append(Deployment(f"groq-large-k{i}", Tier.LARGE, p, cfg.groq_large_model, 0.15, 0.60, priority=0))

    if cfg.gemini_key:
        p = OpenAICompatProvider("gemini", GEMINI_URL, cfg.gemini_key)
        deps.append(Deployment("gemini-small", Tier.SMALL, p, cfg.gemini_small_model, 0.10, 0.40, priority=1))
        deps.append(Deployment("gemini-large", Tier.LARGE, p, cfg.gemini_large_model, 0.30, 2.50, priority=1))

    if cfg.azure_configured:
        p = AzureOpenAIProvider("azure-openai", cfg.azure_endpoint, cfg.azure_key, cfg.azure_api_version)
        deps.append(Deployment("azure-large", Tier.LARGE, p, cfg.azure_deployment, 0.25, 2.00, priority=2))

    return deps
