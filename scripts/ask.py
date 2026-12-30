"""Ask the gateway your own question and see how it was routed.

  python scripts/ask.py "Explain the CAP theorem with an example"
  python scripts/ask.py                       # interactive: type questions, empty line to quit (cache persists in-session)
  python scripts/ask.py "hi" --tier large     # force a tier (small | large)
  python scripts/ask.py "..." --system "You are a terse SQL tutor" --max-tokens 800
Uses real providers if keys are in .env (otherwise mock). Costs ~1 request per new question; repeats are cache hits.
"""
import argparse, asyncio, pathlib, sys
for _s in (sys.stdout, sys.stderr):
    _s.reconfigure(encoding="utf-8", errors="replace")  # Indic scripts on Windows consoles
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from gateway.config import build_deployments
from gateway.providers import MockProvider
from gateway.models import ChatMessage, ChatRequest
from gateway.router import AllProvidersFailed, Router
from langsmith.utils import tracing_is_enabled


def build_req(a, text):
    msgs = ([ChatMessage(role="system", content=a.system)] if a.system else []) + [ChatMessage(role="user", content=text)]
    return ChatRequest(model=a.tier or "auto", messages=msgs, temperature=a.temperature, max_tokens=a.max_tokens)


async def ask(r, a, text):
    try:
        x = await r.handle(build_req(a, text))
    except AllProvidersFailed as e:
        print("\nALL PROVIDERS FAILED:"); [print("  ", t.to_dict()) for t in e.attempts]; return
    print(f"\n{x.content.strip() or '(empty answer - raise --max-tokens; reasoning models spend tokens thinking)'}\n")
    print(f"--- routing: tier={x.tier} | served_by={x.served_by} | cache={'HIT (sim %.2f)' % x.cache_similarity if x.cache_hit else 'miss'}"
          f" | complexity={x.complexity} ({'; '.join(x.reasons)})")
    print(f"--- {x.latency_ms:.0f} ms | tokens in/out={x.prompt_tokens}/{x.completion_tokens} | notional cost ${x.cost_usd:.6f}"
          + (f" | trace={x.trace_id}" if x.trace_id else ""))
    skipped = [(t.deployment, str(t.outcome)) for t in x.attempts if t.outcome != 'ok']
    if skipped: print(f"--- skipped/failed before success: {skipped}")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--tier", choices=["small", "large"])
    ap.add_argument("--system")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 keeps the semantic cache active")
    ap.add_argument("--max-tokens", type=int, default=1024)
    a = ap.parse_args()
    r = Router(build_deployments())
    mode = "MOCK providers" if any(isinstance(d.provider, MockProvider) for d in r.deployments) else "REAL providers"
    print(f"[{mode}] tracing: {'ON' if tracing_is_enabled() else 'off'} | deployments: {', '.join(d.name for d in r.deployments)}")
    if a.question:
        await ask(r, a, a.question)
    else:
        while True:
            try: text = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt): break
            if not text: break
            await ask(r, a, text)
    if tracing_is_enabled():
        from langsmith import Client
        Client().flush()

asyncio.run(main())
