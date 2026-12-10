# How prompts are classified: easy vs hard

## Design choice
The router decides **before** calling any model, on the hot path, so the classifier must be cheap and explainable.
It is a deterministic, rule-based scorer (`gateway/classifier.py`): about 2 ms, $0, no network, and every decision comes with human-readable `reasons`
that are returned in the API response and attached to the LangSmith trace.

The alternative is an LLM or embedding classifier. It would catch semantic difficulty ("Is P equal to NP?") but adds a model call, 100s of ms, cost, and
a new failure mode on the request path. The rules are the baseline; a learned classifier is the upgrade path (see "Next steps").

## The scoring model
`score = sum of signals`, clipped to [0, 1]. **score >= 0.35 -> large model, else small.** Callers can force a tier with `model: "small" | "large"`.

| Signal | Weight | Examples that trigger it |
|---|---|---|
| Long prompt (> 150 words / > 50 words) | +0.30 / +0.15 | pasted documents |
| Contains code | +0.30 | fenced code, `def f(`, `SELECT ... FROM`, `import x` |
| Math vocabulary | +0.25 | integral, matrix, eigenvalue, gradient, theorem |
| **Strong** worked-argument verbs | +0.35 | prove, derive, root cause, pros and cons, justification |
| Reasoning keywords (x each, capped at 0.5) | +0.20 | why, explain, compare, trade-offs, analyze, design, step by step |
| **Soft** advice phrasing | +0.20 | recommend, should I/we, justify, argue, walk me through |
| Engineering task verb | +0.20 | implement, refactor, debug, thread-safe, lock-free |
| Multi-part (first/then/finally, or > 1 question mark) | +0.15 | |
| Long conversation (> 8 messages) | +0.10 | |
| Simple-lookup opener, < 25 words | -0.25 | "What is...", "Translate...", "Define...", "Hi" |
| Indian-language keywords | same as the English ones | समझाओ/तुलना/क्यों, ব্যাখ্যা, விளக்கு, ... (10 languages) |

Why the weights look like this: one weak signal alone (0.2) should **not** escalate, because "Why is the sky blue?" is easy. Two independent signals
should (0.4). The strong verbs are decisive alone because "Prove X" is hard no matter how short it is. Soft phrasing is weak alone because
"Can you recommend a good book?" is easy.

## Worked examples
| Prompt | Signals | Score | Tier |
|---|---|---|---|
| What is the capital of France? | simple-lookup opener (-0.25) | 0.00 | small |
| Why is the sky blue? | 1 reasoning keyword (+0.2) | 0.20 | small |
| Can you recommend a good book? | soft advice (+0.2) | 0.20 | small |
| Prove that the square root of 2 is irrational. | strong verb (+0.35) + reasoning keyword (+0.2) | 0.55 | **large** |
| Compare optimistic and pessimistic locking ... and recommend one with reasons. | compare (+0.2), soft advice (+0.2) | 0.40 | **large** |
| Find the bug: ```python ...``` and rewrite it | code (+0.3), task verb (+0.2) | 0.50 | **large** |
| "Summarize ..." + 150-word pasted article | long prompt (+0.3); the simple-opener discount only applies under 25 words | 0.30 | small |

## Where it fails (measured, not guessed)
Numbers are on the held-out set + dev set; see `docs/BENCHMARKS.md` for method and caveats. Remaining under-routes (hard prompt sent to small):

| Failure class | Example | Why the rules cannot see it | Mitigation |
|---|---|---|---|
| **Short, semantically hard** | "Is P equal to NP?" · "Should I take the job offer?" · "Write a lock-free queue in C++." | No lexical marker; difficulty lives in *meaning* | Learned classifier; or let callers pass `model: "large"` for critical flows |
| **Open-ended advice** | "How should I price my SaaS product?" · "Is it better to rent or buy in Bangalore?" | Reads like a question; needs judgement | Same; the `why`/`should` family is only weakly weighted on purpose |
| **Math without keywords** | "Find the eigenvalues of [[2,1],[1,2]] and show the derivation" (0.25) | One signal, below threshold | Add more math tokens, or LaTeX/matrix literal detection |
| **Hard "why" questions** | "Why did the Roman Empire fall?" (0.20) | Looks identical to "Why is the sky blue?" | Unfixable by rules without over-routing the easy ones |

The opposite error (easy prompt sent to large) has been 0 on every labelled set. It is guarded by the 0.35 threshold plus the soft/strong split.
How that was found: a first v2 draft put "recommend / should I / justify" at +0.35, and 6 of 10 fresh easy prompts ("Recommend a name for my cat",
"Should we meet at 5pm?") were over-routed. Weakening those words fixed it and the 10 prompts are now regression tests.

## Cost of a wrong decision
| Error | Consequence | Safety net |
|---|---|---|
| Over-route (easy -> large) | ~2x tokens price; no quality loss | none needed; visible in the savings stat |
| Under-route (hard -> small) | Possible weak/wrong answer; the costly one | Empty answer from small triggers **quality escalation** to large (`router.py`). Wrong-but-non-empty answers are NOT caught |

That asymmetry is why the threshold was moved *down* (0.45 -> 0.35): when unsure, spend the money.

## Tuning procedure (how to change it safely)
1. Add the failing prompt to `bench/routing_dataset.jsonl` with the correct label **first**.
2. Change a signal in `classifier.py`. Prefer a general signal over a prompt-specific regex.
3. `python bench/run_benchmark.py` and `pytest`; `tests/test_routing_benchmark.py` fails on any over-route or if hard recall drops below 70%.
4. Check `routing_holdout.jsonl` too. If dev improves and held-out does not, you overfit.

## Next steps
- Low-confidence band (score 0.25-0.35): escalate or sample for review instead of silently picking small.
- Train a small logistic-regression / embedding classifier on labelled production traffic; keep the rules as a fallback and as the explanation layer.
- LLM-judge eval for quality-adjusted savings (run both tiers, grade, compare).
- Native-speaker review of the Indian-language keyword lists; none are validated on a language-specific labelled set yet beyond 9 held-in prompts.
