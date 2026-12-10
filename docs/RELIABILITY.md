# Reliability: what is proven, and how

The goal of this layer is not more features. It is evidence that the routing and caching logic that exists is **correct under failure and
under adversarial input**, and that the evidence cannot silently rot.

## 1. Method
1. **Audit by probing.** Read the code for places where a wrong answer or a dead tier is possible and write a throw-away probe for each.
2. **Fix only what the probes confirm.** No new features, no behaviour changes beyond the bugs.
3. **Invariants over examples.** Property-based tests (`hypothesis`) and a seeded fault-injection simulation, so the test inputs are not limited to what I thought of.
   Hypothesis found one bug the probes missed (#6).
4. **Mutation check.** Re-introduce each fixed bug and require the suite to fail (`python scripts/mutation_check.py`, 7/7 caught). This found a weak test
   of my own (a 429-probe test that passed even with the fix removed, because a slower safety net masked it).

## 2. Bugs found and fixed (all pre-existing)
| # | Bug | Consequence | Fix |
|---|---|---|---|
| 1 | Cache key ignored conversation history | "what about food?" in a Tokyo chat served the Paris chat's answer. **Wrong answer across users.** | Cache namespace now hashes system prompt + prior turns (`ChatRequest.cache_context`) |
| 2 | Cache key ignored `max_tokens` | A 5-token truncated answer served to a 2000-token request | `max_tokens` is part of the namespace |
| 3 | Forced `model: "large"` could be answered from small's cache | The "sensitive workload" override silently did not apply | Forced tier is part of the namespace |
| 4 | Unexpected exception (e.g. HTTP 200 with a non-JSON body) became a 500 | One malformed upstream response failed the request instead of failing over | `OpenAICompatProvider` turns bad JSON into a retryable `ProviderError`; the router also catches unclassified exceptions as an upstream fault |
| 5 | Half-open breaker probe could leak (429, own 4xx, crash, client disconnect) | Breaker stayed HALF_OPEN with no probe slot **forever**: that tier was dead until restart | `release_probe()` for outcomes that say nothing about health; plus a stale-probe guard that reclaims a slot after `recovery_s` (covers cancellation) |
| 6 | Storing the same question twice created duplicates | Wasted capacity; lookup's tie-break returned the **older, staler** answer | `store()` replaces an identical entry |

## 3. What the tests assert
Run: `python -m pytest -q` (86 tests, about 30 s, offline). Files: `tests/test_reliability_{cache,breaker,router}.py`.

**Cache (properties over random text/numbers/namespaces)**
- Anything stored is found again (similarity ~1).
- A lookup in a different namespace never hits.
- Different numbers never hit, even with the threshold deliberately lowered to 0.5.
- Size never exceeds `max_entries`; TTL boundary is exact; LRU keeps the newest value.
- Cache context is deterministic and changes when `max_tokens` changes.
- Failures and `temperature > 0.3` are never cached.

**Circuit breaker (random operation sequences)**
- *Safety:* OPEN never admits a call; CLOSED always does; HALF_OPEN admits at most `half_open_max` at one instant.
- *Liveness:* after any sequence of events (including probes that never report back), enough quiet time guarantees a call is admitted again.
- Trips after exactly N consecutive failures; a success resets the count; a failed probe re-opens for a full window.

**Router (seeded fault injection: 503 / 429 / timeout / crash / blank answer / 400, mixed randomly)**
- Every request ends as a result or `AllProvidersFailed`; nothing else escapes (no 500s).
- Accounting is consistent: requests = served + failed; per-deployment counts add up; cost never exceeds the all-large baseline.
- The last attempt is the one that served; a failure never hides a success.
- *Recovery:* once faults stop and time passes, the next easy prompt is served by the small tier again.
- Same invariants hold for 150 **concurrent** requests, and 50 identical concurrent requests leave exactly one cache entry.
- Half-open probes that hit a 429 / 4xx / crash / cancellation never strand the tier.

## 4. Mutation results
| Re-introduced bug | Caught by |
|---|---|
| Cache ignores history/max_tokens/tier | `test_same_last_message_in_different_conversations_never_shares_an_answer` |
| Unexpected exception becomes a 500 | `test_malformed_upstream_payload_fails_over_instead_of_500` |
| Stale-probe guard removed | `test_liveness_never_permanently_dead` |
| 429 / own-4xx do not release the probe | `test_probe_slot_is_released_immediately_not_after_the_stale_guard` |
| Cache store keeps duplicates | `test_lru_eviction_keeps_most_recent` |
| Numeric guard removed | `test_different_numbers_never_hit` |

## 5. Known limits and deliberate decisions (not proven, or not bugs)
- **Degraded mode is by design:** if the large tier is down, a hard prompt is served by the small tier rather than failing. It is never silent
  (`tier` and `attempts` show it), and this is pinned by a test. Whether that is the right policy for your product is a business call.
- **The mock providers are not real providers.** Fault injection proves the *router's* behaviour for the failure shapes it models. Real-provider
  quirks (streaming, partial responses, Retry-After formats) are covered only for the cases in `test_router.py`.
- **The cache embedder is lexical** (feature hashing). The safety invariants above are embedder-independent, but the hit-rate numbers in
  `docs/BENCHMARKS.md` are not. Re-run both suites after swapping in a real embedding model.
- **Blank-answer escalation only.** A wrong but non-empty answer from the small tier is not detected. See `docs/ROUTING.md`.
- A timeout currently retries (`max_retries`) with the full timeout each time, so worst-case latency is `(max_retries+1) x timeout_s`. Not changed here.
- Single process, in-memory state: the cache, cooldowns and breakers are per-process and lost on restart.
