"""Reproducible benchmark:  python bench/run_benchmark.py [--live] [--assumed-output-tokens 300]

Offline (default, zero API calls, deterministic):
  1. Routing accuracy   - classifier vs hand-labelled prompts (bench/routing_dataset.jsonl)
  2. Cache quality      - hit rate on true paraphrases AND false-hit rate on near-miss traps (bench/cache_pairs.jsonl)
  3. Gateway overhead   - classify + cache lookup + routing, measured with zero-latency mock providers
  4. Cost               - tokens x configured per-1M prices vs. an "always use the large model" baseline
--live (uses the keys in .env; ~59 real calls, temperature=1 so the cache is bypassed):
  5. End-to-end latency (p50/p95/p99) and real token usage per tier.

Labels were written independently of the classifier. Ground truth = "which tier is *needed*", a judgement call;
see docs for the limits of that.
"""
from __future__ import annotations

import argparse, asyncio, json, os, pathlib, statistics, sys, time
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("LANGSMITH_TRACING", "false")

from gateway.cache import SemanticCache
from gateway.classifier import ComplexityClassifier
from gateway.config import build_deployments, build_mock_deployments, real_providers_configured
from gateway.models import ChatMessage, ChatRequest
from gateway.providers import MockProvider, ProviderResult, est_tokens
from gateway.router import AllProvidersFailed, Router

HERE = pathlib.Path(__file__).parent


def load(name):
    return [json.loads(l) for l in (HERE / name).read_text(encoding="utf-8").splitlines() if l.strip()]


def req(text, **kw):
    return ChatRequest(messages=[ChatMessage(role="user", content=text)], **kw)


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


# ---------------------------------------------------------------- 1. routing accuracy
def bench_routing(dataset="routing_dataset.jsonl"):
    clf, rows = ComplexityClassifier(), load(dataset)
    cm = Counter()                      # (label, predicted)
    by_cat = defaultdict(lambda: [0, 0])
    errors = []
    for r in rows:
        c = clf.classify(req(r["prompt"]))
        ok = c.tier == r["label"]
        cm[(r["label"], c.tier)] += 1
        by_cat[r["cat"]][0] += ok
        by_cat[r["cat"]][1] += 1
        if not ok:
            errors.append({**r, "predicted": c.tier, "score": c.score, "reasons": c.reasons})
    n = len(rows)
    tp, fn = cm[("large", "large")], cm[("large", "small")]   # fn = hard sent to small  (quality risk)
    tn, fp = cm[("small", "small")], cm[("small", "large")]   # fp = easy sent to large  (wasted $)
    return {
        "n": n, "accuracy": round((tp + tn) / n, 3),
        "hard_recall": round(tp / (tp + fn), 3) if tp + fn else None,       # of truly-hard, share sent to large
        "hard_precision": round(tp / (tp + fp), 3) if tp + fp else None,
        "easy_recall": round(tn / (tn + fp), 3) if tn + fp else None,
        "confusion": {"hard->large": tp, "hard->small (UNDER-route)": fn, "easy->small": tn, "easy->large (OVER-route)": fp},
        "by_category": {k: {"correct": v[0], "total": v[1], "acc": round(v[0] / v[1], 2)} for k, v in sorted(by_cat.items())},
        "errors": errors,
    }


# ---------------------------------------------------------------- 2. cache quality
def bench_cache():
    rows, per_kind = load("cache_pairs.jsonl"), defaultdict(lambda: [0, 0])
    tp = fp = fn = tn = 0
    wrong = []
    for r in rows:
        c = SemanticCache()
        c.store("", r["stored"], {"content": "x"})
        hit, sim = c.lookup("", r["probe"])
        hit = hit is not None
        per_kind[r["kind"]][1] += 1
        per_kind[r["kind"]][0] += hit == r["should_hit"]
        if r["should_hit"]:
            tp, fn = tp + hit, fn + (not hit)
        else:
            fp, tn = fp + hit, tn + (not hit)
        if hit != r["should_hit"]:
            wrong.append({**r, "got_hit": hit, "similarity": round(sim, 3)})
    pos, neg = tp + fn, fp + tn
    return {"pairs": len(rows),
            "true_hit_rate": round(tp / pos, 3),          # paraphrases correctly served from cache
            "false_hit_rate": round(fp / neg, 3),         # DANGEROUS: wrong answer served from cache
            "by_kind": {k: f"{v[0]}/{v[1]}" for k, v in sorted(per_kind.items())}, "wrong": wrong}


# ---------------------------------------------------------------- 3 + 4. offline end-to-end (overhead, cost)
class FixedOutputMock(MockProvider):
    """Zero latency; completion length fixed by assumption so cost is comparable across runs."""
    def __init__(self, name, out_tokens):
        super().__init__(name, latency_s=0.0)
        self.out_tokens = out_tokens

    async def complete(self, model, messages, temperature, max_tokens, params=None):
        self.calls += 1
        return ProviderResult("ok " * self.out_tokens, sum(est_tokens(m.content) for m in messages), self.out_tokens, model)


async def bench_offline_e2e(assumed_out: int):
    # Real Groq list prices from config.py (USD/1M tokens), so the savings ratio is meaningful.
    from gateway.router import Deployment
    deps = [Deployment("small", "small", FixedOutputMock("m-s", assumed_out), "gpt-oss-20b", 0.075, 0.30),
            Deployment("large", "large", FixedOutputMock("m-l", assumed_out), "gpt-oss-120b", 0.15, 0.60)]
    router = Router(deps, max_retries=0)
    rows = load("routing_dataset.jsonl")
    lat = []
    for r in rows:                                   # first pass: all misses
        t = time.perf_counter()
        await router.handle(req(r["prompt"]))
        lat.append((time.perf_counter() - t) * 1000)
    miss_s = router.stats.snapshot()
    hit_lat = []
    for r in rows:                                   # second pass: all exact repeats -> cache
        t = time.perf_counter()
        await router.handle(req(r["prompt"]))
        hit_lat.append((time.perf_counter() - t) * 1000)
    final = router.stats.snapshot()
    n = len(rows)
    return {
        "assumed_output_tokens": assumed_out,
        "overhead_ms_cache_miss": {"p50": round(pct(lat, 50), 2), "p95": round(pct(lat, 95), 2), "p99": round(pct(lat, 99), 2)},
        "overhead_ms_cache_hit": {"p50": round(pct(hit_lat, 50), 2), "p95": round(pct(hit_lat, 95), 2), "p99": round(pct(hit_lat, 99), 2)},
        "pass1_cost_per_request_usd": round(miss_s["notional_cost_usd"] / n, 7),
        "pass1_baseline_per_request_usd": round(miss_s["all_large_baseline_usd"] / n, 7),
        "pass1_saved_pct": miss_s["notional_saved_pct"],
        "pass1_served_by_tier": miss_s["served_by_tier"],
        "pass1+2_saved_pct_with_cache": final["notional_saved_pct"],
        "pass1+2_cache_hit_rate": final["cache_hit_rate"],
    }


# ---------------------------------------------------------------- 5. live
async def bench_live():
    if not real_providers_configured():
        return {"skipped": "no provider keys in .env"}
    router = Router(build_deployments(), max_retries=1)
    rows, lat, per_tier, errs, cost, base = load("routing_dataset.jsonl"), defaultdict(list), Counter(), 0, 0.0, 0.0
    for r in rows:
        try:
            x = await router.handle(req(r["prompt"], temperature=1.0, max_tokens=300))
        except AllProvidersFailed:
            errs += 1
            continue
        lat[x.tier].append(x.latency_ms)
        per_tier[x.tier] += 1
        cost += x.cost_usd
        base += x.baseline_cost_usd
        await asyncio.sleep(2.2)                     # stay under free-tier RPM
    ok = sum(per_tier.values())
    out = {"requests": len(rows), "failed": errs, "served_by_tier": dict(per_tier),
           "cost_per_request_usd": round(cost / ok, 7) if ok else None,
           "baseline_per_request_usd": round(base / ok, 7) if ok else None,
           "saved_pct": round(100 * (base - cost) / base, 1) if base else None, "stats": router.stats.snapshot()}
    for t, xs in lat.items():
        out[f"latency_ms_{t}"] = {"n": len(xs), "p50": round(pct(xs, 50)), "p95": round(pct(xs, 95)), "mean": round(statistics.mean(xs))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--assumed-output-tokens", type=int, default=300)
    a = ap.parse_args()
    res = {"routing": bench_routing(), "routing_holdout": bench_routing("routing_holdout.jsonl"), "cache": bench_cache(),
           "offline_e2e": asyncio.run(bench_offline_e2e(a.assumed_output_tokens))}
    if a.live:
        from dotenv import load_dotenv  # type: ignore
        load_dotenv(ROOT / ".env")
        res["live"] = asyncio.run(bench_live())
    (HERE / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
