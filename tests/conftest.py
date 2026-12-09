import json
import os

# Must be set before `gateway` is imported (it loads .env, which must never switch tests to live APIs).
os.environ["GATEWAY_PROVIDER"] = "mock"
os.environ["LANGSMITH_TRACING"] = "false"

import pytest
from langsmith import Client


@pytest.fixture
def clock():
    class Clock:
        t = 0.0
        def __call__(self): return self.t
    return Clock()


class _Resp:
    status_code, text, content, headers = 200, "{}", b"{}", {}
    def json(self): return {}
    def raise_for_status(self): pass


class _Session:
    """Stands in for `requests.Session` so LangSmith 'uploads' go into a list instead of the network."""
    headers: dict = {}
    def __init__(self): self.calls = []
    def request(self, method, url, **kw):
        self.calls.append((method, url, kw.get("data") or kw.get("json"))); return _Resp()
    def mount(self, *a, **k): pass
    def close(self): pass


class LangSmithCapture:
    def __init__(self):
        self.session = _Session()
        self.client = Client(api_url="http://fake", api_key="x", session=self.session, auto_batch_tracing=False, info={})

    @property
    def runs(self) -> dict:
        """run_id -> merged dict of all POST/PATCH payloads for that run."""
        out: dict = {}
        for method, url, data in self.session.calls:
            if not url.endswith("/runs") and "/runs/" not in url:
                continue
            payload = json.loads(data) if isinstance(data, (bytes, str)) else (data or {})
            if payload.get("id"):
                out.setdefault(payload["id"], {}).update({k: v for k, v in payload.items() if v is not None})
        return out

    def by_name(self, name):
        return [r for r in self.runs.values() if r.get("name") == name]


@pytest.fixture
def ls():
    from langsmith import tracing_context
    cap = LangSmithCapture()
    with tracing_context(enabled=True, client=cap.client):
        yield cap
