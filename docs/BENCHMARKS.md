# Benchmarks

Reproduce: `python bench/run_benchmark.py` (offline, deterministic, zero API calls) · `--live` adds real-provider latency/cost.
Raw output: `bench/results.json`. Data: `bench/routing_dataset.jsonl` (59 prompts), `bench/cache_pairs.jsonl` (24 pairs).

## Method and honest limits
- **Labels** ("which tier is needed") are hand-written, independent of the classifier. They are a judgement call, not ground truth.
- **59 prompts is a smoke test, not a statistical sample**; treat differences of a few points as noise.
- The set is **deliberately adversarial** (6 short-but-hard, 6 keyword-but-easy, 2 long-but-easy traps). Production traffic is usually easier,
  so the "natural-only" row is the better guide to everyday behaviour, and the full row is the better guide to worst case.
- Offline cost uses real Groq list prices from `config.py` but an **assumed 300 output tokens**; absolute dollars are illustrative, ratios are meaningful.
- Offline latency is gateway overhead only (providers are zero-latency mocks). End-to-end latency needs `--live`.

## 1. Routing accuracy (classifier vs labels)
Two sets: **dev** (69 prompts; the classifier was tuned against it) and **held-out** (24 prompts, written and frozen *before* tuning).
Held-out is the number to trust, with one caveat: after seeing the dev failures I added regex terms (`thread-safe`, `lock-free`) that also appear in
two held-out prompts, so held-out is mildly contaminated. Treat it as an optimistic estimate.

| Version | Set | n | Accuracy | Hard recall | Easy recall (no over-route) |
|---|---|---|---|---|---|
| v1 (threshold 0.45) | dev | 59 | 72.9% | 38.5% (10/26) | 100% |
| v1 | held-out | 24 | 62.5% | 30.8% (4/13) | 100% |
| **v2 (threshold 0.35 + new signals)** | dev | 69 | **89.9%** | **73.1%** (19/26) | 100% (43/43) |
| **v2** | held-out | 24 | **87.5%** | **76.9%** (10/13) | 100% (11/11) |

(Dev grew from 59 to 69 because 10 fresh easy prompts using "recommend / should I / justify / walk me through" were added after a first v2 draft
over-routed 6 of them. See `docs/ROUTING.md`.)

v2 confusion on held-out: 11 easy to small, **0 easy to large** (over-route), 10 hard to large, **3 hard to small** (under-route).
Remaining misses are short prompts whose difficulty is semantic, not lexical ("Is P equal to NP?", "How should I price my SaaS product?").
`tests/test_routing_benchmark.py` gates both sets: zero over-routes and hard recall >= 70%.

## 2. Cache (HashingEmbedder, threshold 0.90)
| Metric | Result |
|---|---|
| True-hit rate (paraphrases/case/punctuation/native digits) | 50% (6/12 should-hit pairs; exact, case, punctuation, Indic punctuation and ०-९ digits all hit; all 6 misses are plain paraphrases) |
| **False-hit rate** (near-miss traps: numbers, entity/intent/antonym/negation swaps, Indic) | **0%** (0/12), the number that matters; a wrong cached answer is worse than a miss |
| Plain paraphrases | **0/6** hit (similarity 0.60–0.89 < 0.90) |

The embedder is lexical (feature hashing), so it catches surface-form repeats, not meaning. The designed fix is a real embedding model behind the
existing `Embedder` protocol. Expect paraphrase hits to rise, which then makes the false-hit guards (numeric check, namespace) matter more, so re-run this suite after swapping.
In the workload below, hit rate is **50% only because pass 2 replays pass 1 verbatim**; it is an upper bound, not a prediction.

## 3. Gateway overhead and cost (offline, 69 dev prompts, 2 passes)
| Metric | Value |
|---|---|
| Overhead, cache miss (classify + lookup + route) | p50 **1.9 ms** · p95 2.7 ms · p99 5.6 ms |
| Overhead, cache hit | p50 **1.1 ms** · p95 1.8 ms · p99 3.2 ms |
| Cost / request (small=gpt-oss-20b, large=gpt-oss-120b, 300 out tokens) | **$0.000117** vs $0.000183 all-large baseline |
| Savings from routing alone | **36.1%** (50 small / 19 large); was 41.5% on v1 |
| Savings with cache (pass 2 = exact repeats) | 68.1% |

**Savings fell from 41.5% to 36.1% and that is the point:** v1 saved more because it sent hard prompts to the small model. The extra ~5 points
were quality being given away. Overhead is negligible next to LLM latency (hundreds of ms to seconds). Quality-adjusted savings still need a judged eval (below).

## 4. Live (real providers), run `python bench/run_benchmark.py --live`
_Not yet run in this document._ Fills in: end-to-end p50/p95 per tier, real token usage and cost/request, any 429s/failovers.
Throttled to ~1 request / 2.2 s to respect free-tier limits (≈2.5 min, 59 calls).

## What would make this production-grade
1. Grow the dataset to ~300–500 prompts sampled from real traffic; stratify by language and domain.
2. Quality-adjusted metric: run both tiers on each prompt, grade with an LLM judge (spot-checked by humans), report the win/tie rate of small vs large.
3. Track under-route and over-route rates separately in CI, with a regression gate.
