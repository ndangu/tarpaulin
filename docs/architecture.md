# Architecture

Tarpaulin implements course management with role-based access control and
two model-assisted features: natural-language course queries and degree
planning. Both treat the model as an untrusted interpreter of user intent.
Authorization, query execution, schedule construction and validation remain
server-side responsibilities.

[README](../README.md) · [OpenAPI contract](openapi.yaml) · [Deployment](deployment.md)

## Modules

| Module | Responsibility |
|---|---|
| `main.py` | Routes, Auth0 JWT verification, role and owner checks, Datastore and Cloud Storage access |
| `tarpaulin/insights.py` | The ask pipeline: plan validation, scoped executor, grounded summary |
| `tarpaulin/catalog.py` | Course catalog: prerequisites as an AND of ORs, seasons, validation (acyclic, known codes) |
| `tarpaulin/planner.py` | The deterministic planner, the lower bound, the independent checker, what-if |
| `tarpaulin/planner_ai.py` | Goals → settings, and the grounded plan explanation |
| `tarpaulin/llm_cache.py` | LRU cache of validated model answers |

## Request checks

Protected routes validate applicable request fields, authenticate the caller
and enforce role and ownership restrictions. Responses distinguish malformed
requests (`400`), invalid or missing credentials (`401`), insufficient
permissions (`403`) and resource or domain errors (`404`, `409`, `422`). JWTs are verified with PyJWT against Auth0's
signing keys (fetched once and cached, 10 s timeout).

## Ask your course data (`POST /insights/ask`)

```
question -> LLM -> small JSON plan -> validate against an allow-list
         -> server applies the caller's scope (admin: all; instructor: courses
            they teach; student: courses they're in)
         -> plain-Python executor -> numbers
         -> LLM -> one-sentence summary -> shown only if every number matches
```

## Degree planner (`POST /planner/plan`, `POST /planner/whatif`, `GET /catalog`)

```
goals -> LLM -> settings JSON -> validate (allow-list + catalog)
      -> planner.py (no AI) -> plan -> independent checker
      -> plan + recorded reasons -> LLM -> explanation -> grounding check
```

The planner places courses term by term, prioritizing courses on the longest
prerequisite chains (critical path) and once-a-year offerings. It tries four
ranking rules and keeps the shortest plan. A lower bound on the number of terms establishes an optimality certificate
when a plan attains it. Other feasible plans are heuristic results, not
guaranteed optima. Infeasibility responses report the applicable constraint
or bound.

## Caching model calls

Every model call goes through `llm_cache.py` first:

```
key = sha256(step, model, prompt version, full system prompt, [owner], exact input)
hit  -> stored answer, no model call
miss -> model -> validate / grounding check -> passed: store and return
                                            -> failed: repair, template or 422; nothing stored
```

Plans and settings are shared across callers; summaries and explanations are
cached per owner. Query results are never cached. The cache lives in one
process: each instance has its own, and a restart clears it.

## Design decisions

| Decision | Why |
|---|---|
| The model writes a small plan or settings, never a query or the plan itself | Restrict the model to a validated data contract rather than executable queries |
| The model sees the question or goals and the public catalog; the summary and explanation steps also see the caller's own scoped result, nothing more | Limit model context to public catalog data and results authorized for the caller |
| Permissions are applied on the server, after the model | Resolve authorization independently of model-generated query parameters (covered by injection tests) |
| Numbers come from the executor, not the model | A summary with a number that is not in the result falls back to a template |
| One repair round for invalid structured inputs, then 422 | Bound retries and return a validation error if structured inputs remain invalid |
| Cache only answers that passed validation or grounding | Exclude outputs that fail validation from the cache |
| Summaries and explanations are cached per owner | Two students with the same numbers still do not share one (tested) |
| An independent checker that shares no code with the planner | Detect violations of independently implemented planning constraints before returning a plan; violations produce a 500 |
| 8 s model timeout, no retries, `503` with `Retry-After` | Bound the duration of each model call and expose retryable failures |

## Measurements

| Measurement | Result |
|---|---|
| Random catalogs (4-18 courses, "or" groups, co-requisites, seasons; `evals.planner_quality --cases 20000 --small 2000`) | 15,033 plans, 4,967 correctly reported impossible |
| Plans rejected by the independent checker | 0 of 15,033 |
| Optimal vs. exhaustive search (small cases) | 99.1% of 1,633; worst gap 2 terms |
| "Impossible" answers confirmed by exhaustive search | 352 of 352 |
| Planning time, sample OSU catalog | p50 0.44 ms, p95 0.69 ms (1,000 runs) |
| Server overhead around the AI step (`evals.bench_overhead`) | p50 1.4-1.5 ms, p95 1.6-2.2 ms |
| Model calls in a replayed workload, fake model (`evals.cache_replay`) | 520 → 186 (334 avoided); a cache hit costs about 10 µs |

Cache replay by step (30 questions asked by each of three roles, 40 planner
goals, then everything again as a second visit):

| Step | Calls, no cache | Calls, cache | Hit rate |
|---|---|---|---|
| Question → plan | 180 | 30 | 83.3% |
| Summary | 180 | 90 | 50.0% |
| Goals → settings | 80 | 40 | 50.0% |
| Plan explanation | 80 | 26 | 67.5% |

Not yet evaluated with a real model (requires an API key): accuracy with a real model
(`python -m evals.run_eval`, `python -m evals.run_planner_eval`) and tokens
saved per cache hit (`python -m evals.cache_replay --real`).

## Data caveats

Prerequisites and units come from the OSU catalog (October 2026), limited to
30 courses. Offered seasons come from the OSU-Cascades 2026-27 forecast where
listed. Difficulty is a heuristic from course level, and the "example-core"
requirements are an example, not an official degree audit.
