# Tarpaulin

[![tests](https://github.com/ndangu/tarpaulin/actions/workflows/ci.yml/badge.svg)](https://github.com/ndangu/tarpaulin/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Tarpaulin is a course management API with natural-language queries and degree
planning.

The Flask REST API uses Auth0 authentication, role-based access control (RBAC)
and Google Cloud persistence. A language model translates user intent into
structured inputs; the server validates and authorizes requests, computes
results and checks generated explanations.

```
POST /planner/plan   {"goals": "finish by June 2028, max 12 units, lighter spring"}
-> a term-by-term plan with recorded course reasons and independent validation
```

**Contents:** [Features](#features) · [Installation](#installation) ·
[Usage](#usage) · [API](#api) · [How it works](#how-it-works) ·
[Project structure](#project-structure) · [Testing](#testing) ·
[Dependencies](#dependencies) · [Security](#security) ·
[Scalability](#scalability) · [Deployment](#deployment) ·
[Contributing](#contributing) · [Limitations](#limitations) · [License](#license)

## Features

- **Course management:** 18 endpoints for users, avatars, courses, enrollment,
  academic progress, and planning, with JWT authentication and role/ownership
  checks where required.
- **Course insights:** translate natural-language questions into validated
  query plans and compute answers within the caller's authorized scope.
- **Degree planning:** schedule courses around prerequisites, co-requisites,
  offering terms and workload constraints; independently validate every plan.
- **Validated caching:** cache model outputs by input and model configuration,
  with owner isolation for private summaries and explanations.

### Validation results

| Check | Recorded result |
|---|---|
| Independent plan validation | 0 violations in 15,033 generated plans |
| Optimality against exhaustive search (small catalogs) | 99.1% of 1,633 cases |
| Cache replay with a model test double | 334 of 520 calls avoided |
| Server overhead around model calls | p95 below 2.5 ms |

Authorization tests include adversarial model inputs. Real-model accuracy is
not yet measured; see [architecture](docs/architecture.md) for the workloads.

## Installation

Requires Python 3.12. Tests need no Google Cloud account.

```bash
git clone https://github.com/ndangu/tarpaulin.git
cd tarpaulin
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-dev.txt    # development dependencies
```

## Usage

Running the server needs Google Cloud credentials (Datastore and a Cloud
Storage bucket) and an Auth0 application. Set the variables below in your
shell (`.env.example` lists them), then:

```bash
python main.py                     # http://localhost:8080
```

### Configuration

| Variable | Required | Purpose |
|---|---|---|
| `AUTH0_DOMAIN`, `AUTH0_CLIENT_ID`, `AUTH0_CLIENT_SECRET` | yes | Login and JWT verification |
| `PHOTO_BUCKET` | yes | Cloud Storage bucket for avatars |
| `ANTHROPIC_API_KEY` | no | Enables the AI features; without it, the planner still works from explicit settings with template explanations |
| `INSIGHTS_MODEL` | no | Model for the AI features (default `claude-haiku-5-5`) |
| `FLASK_DEBUG` | no | `1` turns on debug mode locally; never set in production |

## API

| Area | Endpoints |
|---|---|
| Users | `POST /users/login`, `GET /users`, `GET /users/{id}`, avatar `POST`/`GET`/`DELETE /users/{id}/avatar` |
| Courses | `POST`/`GET /courses`, `GET`/`PATCH`/`DELETE /courses/{id}`, `PATCH`/`GET /courses/{id}/students` |
| Insights | `POST /insights/ask` |
| Planner | `GET /catalog`, `PUT /users/{id}/completed`, `POST /planner/plan`, `POST /planner/whatif` |

The full contract, with request and response schemas, is in
[docs/openapi.yaml](docs/openapi.yaml).

## How it works

```text
question / goals → model → structured plan / settings → validation
                 → authorized server-side computation → result
                 → model summary / explanation → grounding checks
```

1. Translate a question or planning goal into a constrained JSON object; the
   model does not execute queries or construct the final course schedule.
2. Validate the model output against allowed fields and values. Apply the
   caller's role and ownership scope independently of the model.
3. Compute the answer in Python. The planner prioritizes prerequisite
   critical paths and scarce course offerings; a separate checker verifies
   the resulting schedule.
4. Check numeric claims against the computed result, along with course and
   term references in plan explanations. Use a template if the grounding
   check fails.

See [architecture](docs/architecture.md) for the two pipelines, validation
boundaries, caching and measurements.

## Project structure

```
tarpaulin/
├── main.py              Flask API (App Engine entrypoint)
├── tarpaulin/           catalog, planner, AI steps, LLM cache
│   └── data/            sample OSU CS catalog
├── evals/               planner quality, accuracy, cache and latency evals
│   └── results/         recorded evaluation results
├── scripts/             one-off setup (seed users)
├── tests/               pytest suite with a fake Datastore
├── docs/                architecture, OpenAPI spec, deployment
├── app.yaml             App Engine config (secrets in a gitignored file)
├── requirements.txt     runtime dependencies
└── requirements-dev.txt test and lint tools
```

## Testing

```bash
python -m pytest
flake8
```

The recorded passing run reports `135 passed`. Tests use an in-memory fake Datastore
and a stubbed JWT verifier; 8 run the real JWT check against a local RSA key.
They include property-based tests (Hypothesis) over random prerequisite graphs
and a counting model test double for the caches.

| Command | What it checks | Expected result |
|---|---|---|
| `python -m evals.planner_quality --cases 20000 --small 2000` | Plan validity and optimality on random catalogs | 0 violations; 99.1% optimal |
| `python -m evals.bench_overhead` | Server time around the AI step | p95 under 2.5 ms |
| `python -m evals.cache_replay` | Model calls saved by the cache (model test double) | 520 → 186 |

GitHub Actions runs flake8 and the test suite on every push and pull request.

## Dependencies

| Package | Version | Used for |
|---|---|---|
| [Flask](https://flask.palletsprojects.com/) | 3.1.3 | REST API |
| [gunicorn](https://gunicorn.org/) | 23.0.0 | Production server |
| [google-cloud-datastore](https://pypi.org/project/google-cloud-datastore/) | 2.20.1 | Users and courses |
| [google-cloud-storage](https://pypi.org/project/google-cloud-storage/) | 2.18.2 | Avatars |
| [PyJWT](https://pyjwt.readthedocs.io/) (crypto) | 2.15.1 | Auth0 JWT verification |
| [requests](https://requests.readthedocs.io/) | 2.34.2 | Auth0 calls |
| [anthropic](https://github.com/anthropics/anthropic-sdk-python) | ≥ 0.40 | Optional AI features |

Development dependencies are listed in [requirements-dev.txt](requirements-dev.txt).
Dependabot checks for updates monthly.

## Security

- **Authentication:** Auth0 JWTs verified with PyJWT, RS256 only, against
  Auth0's signing keys (cached, 10 s timeout). Tests attack the real check
  with expired, wrong-audience, wrong-issuer, unknown-key, unsigned, tampered
  and HS256 algorithm-confusion tokens.
- **Authorization:** protected routes validate inputs, authenticate the caller and enforce
  role and ownership checks as applicable.
- **AI boundary:** validate structured model output against an allow-list;
  enforce authorization independently before accessing protected data. Send
  only the permitted result to the summarization step.
- **Secrets:** read from environment variables (set in the shell locally, from
  a gitignored `secret_env.yaml` on App Engine); none are committed.

Report vulnerabilities privately through **Security → Report a vulnerability**
on GitHub. Do not include sensitive details in public issues.

## Scalability

- Requests are stateless apart from Datastore, which scales on its own, so App
  Engine can add instances; `app.yaml` currently caps scaling at one instance
  to limit resource usage.
- Planning latency was 0.69 ms at p95 on the sample catalog. Model calls
  introduce external latency; each has an 8 s timeout and no automatic
  retries. Retryable model failures produce `503` with `Retry-After`.
- The model-call cache lives in each process. With several instances, it
  would move to a shared store such as Memorystore (Redis) so hits are shared.

## Deployment

The original 13 course-management endpoints were deployed to App Engine.
The extended version with AI features runs locally and in CI; it is not
currently deployed. [docs/deployment.md](docs/deployment.md) has the steps.

## Contributing

Add regression tests for changed routes or planning rules. Use the in-memory
Datastore and injected model clients in tests; do not require cloud credentials.
Run `flake8` and `python -m pytest` before opening a pull request. Update the
OpenAPI contract for changes to request or response semantics, and document
any changes to authorization or planning constraints.

Follow the repository's [.flake8](.flake8) configuration (79-character line
limit, subject to configured exemptions) and Google-style docstrings.

## Limitations

- AI accuracy with a real model is not measured yet; the evals are built
  (`python -m evals.run_eval`, `python -m evals.run_planner_eval`) and need an
  API key.
- Cache timing may reveal whether a shared input was previously cached;
  owner-specific outputs are isolated by cache key.
- The catalog covers 30 OSU CS courses, and its "example-core" requirements
  are an example, not an official degree audit.

## Credits

- Started as a course project for Cloud Application Development (CS 493) at
  Oregon State; the AI insights, degree planner and evaluations were added
  after.
- Developed with AI-assisted pair programming (Claude). The evaluation scripts document the reported workloads.

## License

[MIT](LICENSE)
