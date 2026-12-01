"""Server-side request overhead benchmark excluding model latency.

- An instant fake model -> times routing, validation, scoping, execution
  and the template summary, not the model.
- p50 and p95 over 300 requests, uncached and as a plan cache hit.
- Real latency = this plus the model's own time.

    python3 evals/bench_overhead.py
"""

import json
import statistics
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import main  # noqa: E402
from evals.run_eval import seed_courses  # noqa: E402
from tarpaulin import insights  # noqa: E402
from tests.fake_datastore import (  # noqa: E402
    Entity,
    FakeClient,
    PropertyFilter,
)


PLANS = [
    {
        "metric": "list_courses",
        "filters": {},
        "group_by": None,
        "sort": "desc",
        "limit": 10,
    },
    {
        "metric": "avg_enrollment",
        "filters": {},
        "group_by": "subject",
        "sort": "desc",
        "limit": 10,
    },
    {
        "metric": "enrollment_total",
        "filters": {"term": "fall-26"},
        "group_by": None,
        "sort": "desc",
        "limit": 10,
    },
]


class InstantLLM:
    """A fake model that answers instantly with a fixed plan."""

    def __init__(self):
        """Start cycling through the sample plans."""
        self.i = 0

    def complete(self, system, user, max_tokens=300):
        """Return the next sample plan, or no summary."""
        if system == insights.SUMMARY_SYSTEM:
            return ""  # force template summarization to exclude model latency
        self.i += 1
        return json.dumps(PLANS[self.i % len(PLANS)])


def run(n_courses=1500, n_requests=300):
    """Seed the fake store, send requests, and print the p50 and p95."""
    db = FakeClient()
    main.db_client = lambda: db
    main.datastore.Entity = Entity
    main.PropertyFilter = PropertyFilter
    main.verify_jwt = lambda req: {
        "sub": req.headers["Authorization"].split(":", 1)[1]
    }
    for sub, role in (("admin", "admin"), ("inst", "instructor")):
        u = Entity(key=db.key(main.USERS))
        u.update({"sub": sub, "role": role})
        db.put(u)
    for c in seed_courses(n_courses):
        e = Entity(key=db.key(main.COURSES))
        e.update({k: v for k, v in c.items() if k != "id"})
        db.put(e)
    main.insights_llm = lambda: InstantLLM()
    client = main.app.test_client()
    out = {}
    for label, cache in (("uncached", False), ("cache hit", True)):
        lat = []
        for i in range(n_requests):
            if not cache:
                main._plan_cache = insights.PlanCache()
            t0 = time.perf_counter()
            r = client.post(
                "/insights/ask",
                json={"question": f"q{i % 3}"},
                headers={"Authorization": "Bearer x:admin"},
            )
            lat.append((time.perf_counter() - t0) * 1000)
            assert r.status_code == 200, r.get_json()
        lat.sort()
        out[label] = (statistics.median(lat), lat[int(0.95 * (len(lat) - 1))])
    print(
        f"{n_courses} courses, {n_requests} requests each, model time excluded"
    )
    for k, (p50, p95) in out.items():
        print(f"  {k:10} p50 {p50:6.1f} ms   p95 {p95:6.1f} ms")


if __name__ == "__main__":
    run()
