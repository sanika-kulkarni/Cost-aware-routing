"""LangSmith tracing helpers.

Tracing is ON only when LANGSMITH_TRACING=true and LANGSMITH_API_KEY is set (free Developer plan is enough).
Otherwise `@traceable` is a near-zero-cost no-op, so the gateway and tests run fully offline.

Run-type mapping (so LangSmith renders each hop properly):
  chain     gateway.route, gateway.classify
  retriever gateway.cache.lookup      (a cache is a retrieval step)
  tool      gateway.breaker.check, gateway.cache.store
  llm       gateway.provider.call     (carries ls_provider / ls_model_name / usage_metadata -> tokens + cost columns)
"""
from __future__ import annotations

from langsmith import traceable  # re-exported
from langsmith.run_helpers import get_current_run_tree

__all__ = ["traceable", "add_metadata", "current_trace_id"]


def add_metadata(md: dict) -> None:
    """Attach key/values to the run we're currently inside (no-op if tracing is off)."""
    rt = get_current_run_tree()
    if rt is not None:
        rt.add_metadata(md)


def current_trace_id() -> str:
    rt = get_current_run_tree()
    return str(rt.trace_id) if rt is not None else ""
