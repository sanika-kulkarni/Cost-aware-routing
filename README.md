# Cost-Aware Routing Gateway

OpenAI-compatible gateway: easy prompts -> small fast open-source model, hard prompts -> larger model
(gpt-oss-20b on Groq; Gemini / Azure OpenAI optional). Semantic cache, per-key 429 cooldowns, circuit breakers,
latency-aware failover, and LangSmith tracing on every hop. Runs fully offline with mock providers.

![Architecture](architecture.png)

## Quick start (Windows)
```
.venv\Scripts\activate
python -m pytest -q              # 97 tests, offline, zero API calls
python scripts\demo.py           # offline demo (mock providers)
copy .env.example .env           # add GROQ_API_KEY (+ optional GEMINI / AZURE / LANGSMITH keys)
python scripts\live_smoke.py     # ~10 real calls: validates keys/models, shows a cache hit
python scripts\burst.py 40       # optional: provoke a real free-tier 429 and watch the cooldown
uvicorn gateway.main:app --reload
```
```
curl -X POST localhost:8000/v1/chat/completions -H "content-type: application/json" ^
  -d "{\"messages\":[{\"role\":\"user\",\"content\":\"What is the capital of France?\"}]}"
curl localhost:8000/v1/stats
curl -X POST "localhost:8000/admin/chaos/small-a?mode=rate_limit"   # mock mode only: fail | rate_limit | ok
```

## Streaming & logging
- `"stream": true` returns OpenAI-style SSE (`chat.completion.chunk` events, `data: [DONE]`; `stream_options.include_usage` supported).
  The full answer is produced first (so failover, breakers, cache and the quality gate all apply) and then replayed in word-sized
  chunks: clients that require streaming work, but time-to-first-token is not improved.
- Logs are JSON lines on stderr (`LOG_FORMAT=text` for dev, `LOG_LEVEL`). Every request has a `request_id` (your `X-Request-ID` if
  it is `[A-Za-z0-9._-]{1,64}`, else generated), echoed in the `x-request-id` response header and on every log line, including
  failover / rate-limit / breaker events. Prompts, answers and tokens are never logged.

## Docker
```
copy .env.example .env           # set PRIVATE_TOKEN (+ provider keys); GATEWAY_PROVIDER=mock works with no keys
docker compose up --build
curl localhost:8000/healthz
curl localhost:8000/v1/stats -H "Authorization: Bearer <PRIVATE_TOKEN>"
```
`.env` is passed at runtime, never copied into the image. Runs a single worker (cache/breakers are in-memory) and is published on `127.0.0.1` only.

## Config (.env, never committed)
Deployments are built from whichever keys exist. `GROQ_API_KEY`, `GROQ_API_KEY_2..9` (keys you legitimately own),
`GEMINI_API_KEY`, `AZURE_OPENAI_*`. `GATEWAY_PROVIDER=mock` forces offline mode.
Limits: bodies over `MAX_BODY_BYTES` get 413, and chat requests over `RATE_LIMIT_RPM` or `DAILY_TOKEN_BUDGET` get 429
(see `.env.example`). `tools`, `logprobs` and `n > 1` are rejected with 422.

Tracing (off by default): `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`; add `LANGSMITH_HIDE_INPUTS=true` to keep prompts local.

## Benchmarks
Routing accuracy, cache hit/false-hit rate, gateway overhead and cost savings: [docs/BENCHMARKS.md](docs/BENCHMARKS.md) (`python bench/run_benchmark.py`). How prompts are classified, with failure cases: [docs/ROUTING.md](docs/ROUTING.md). What is proven about routing/caching reliability (property tests, fault injection, mutation check): [docs/RELIABILITY.md](docs/RELIABILITY.md).

## Layout
`gateway/` classifier · cache · breaker · providers · router · tracing · config · main | `tests/` | `scripts/`
