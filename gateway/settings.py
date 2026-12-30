"""The one place environment variables are read (the .env file is loaded in `gateway/__init__.py`).

Every setting, its default and its meaning is documented in `.env.example`. `Settings.from_env()` is cheap and reads the
environment at call time, so tests can pass their own mapping instead of mutating `os.environ`."""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass


def _clean(value: str | None) -> str:
    return (value or "").strip()


@dataclass(frozen=True)
class Settings:
    gateway_provider: str = "auto"            # auto | mock
    private_token: str = ""                   # bearer token for every route except /healthz
    log_format: str = "json"                  # json | text
    log_level: str = "INFO"
    max_body_bytes: int = 262_144
    rate_limit_rpm: int = 120                 # 0 = off
    daily_token_budget: int = 0               # 0 = off

    groq_keys: tuple[str, ...] = ()
    groq_small_model: str = "openai/gpt-oss-20b"
    groq_large_model: str = "openai/gpt-oss-120b"

    gemini_key: str = ""
    gemini_small_model: str = "gemini-3.1-flash-lite"
    gemini_large_model: str = "gemini-3.5-flash"

    azure_key: str = ""
    azure_endpoint: str = ""
    azure_deployment: str = ""
    azure_api_version: str = "2024-10-21"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        env = os.environ if env is None else env
        d = cls()

        def get(name: str, default: str = "") -> str:
            return _clean(env.get(name)) or default

        groq_names = ["GROQ_API_KEY", *(f"GROQ_API_KEY_{i}" for i in range(2, 10))]
        return cls(
            gateway_provider=get("GATEWAY_PROVIDER", d.gateway_provider).lower(),
            private_token=get("PRIVATE_TOKEN"),
            log_format=get("LOG_FORMAT", d.log_format).lower(),
            log_level=get("LOG_LEVEL", d.log_level).upper(),
            max_body_bytes=int(get("MAX_BODY_BYTES", str(d.max_body_bytes))),
            rate_limit_rpm=int(get("RATE_LIMIT_RPM", str(d.rate_limit_rpm))),
            daily_token_budget=int(get("DAILY_TOKEN_BUDGET", str(d.daily_token_budget))),
            groq_keys=tuple(k for k in (get(n) for n in groq_names) if k),
            groq_small_model=get("GROQ_SMALL_MODEL", d.groq_small_model),
            groq_large_model=get("GROQ_LARGE_MODEL", d.groq_large_model),
            gemini_key=get("GEMINI_API_KEY"),
            gemini_small_model=get("GEMINI_SMALL_MODEL", d.gemini_small_model),
            gemini_large_model=get("GEMINI_LARGE_MODEL", d.gemini_large_model),
            azure_key=get("AZURE_OPENAI_API_KEY"),
            azure_endpoint=get("AZURE_OPENAI_ENDPOINT"),
            azure_deployment=get("AZURE_OPENAI_DEPLOYMENT"),
            azure_api_version=get("AZURE_OPENAI_API_VERSION", d.azure_api_version),
        )

    @property
    def azure_configured(self) -> bool:
        return bool(self.azure_key and self.azure_endpoint and self.azure_deployment)

    @property
    def real_providers_configured(self) -> bool:
        # Azure counts once key + endpoint are set (a missing deployment name is reported by build_deployments, not hidden here).
        return bool(self.groq_keys or self.gemini_key or (self.azure_key and self.azure_endpoint))
