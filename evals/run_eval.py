"""Course insight evaluation against expected query results.

- exec_accuracy: the predicted plan returns the gold plan's result for
  that role (as in text-to-SQL); exact_plan is the stricter match.
- scope_violations: rows outside the caller's scope (must be 0).
- Also valid, first_try, planner p50/p95 and a cache-hit time.
- --fake answers with the gold plans -> checks the harness, not a model.

    ANTHROPIC_API_KEY=... python3 evals/run_eval.py   # real model
    python3 evals/run_eval.py --fake                  # harness check
"""

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tarpaulin import insights  # noqa: E402


SUBJECTS, TERMS = (
    ["CS", "MTH", "ST", "PH"],
    ["fall-26", "winter-27", "spring-27"],
)


def seed_courses(n=40, seed=7):
    """Build n random courses with unique subject and number pairs."""
    assert n <= 1900, "only ~2,000 unique subject/number pairs exist"
    rng = random.Random(seed)
    courses, seen = [], set()
    while len(courses) < n:
        subj, num = rng.choice(SUBJECTS), rng.choice(range(101, 600))
        if (subj, num) in seen:
            continue
        seen.add((subj, num))
        courses.append(
            {
                "id": 5000 + len(courses),
                "subject": subj,
                "number": num,
                "title": f"{subj} {num}",
                "term": rng.choice(TERMS),
                "instructor_id": rng.choice(range(1001, 1006)),
                "enrollment": rng.sample(
                    range(2001, 2061), rng.randint(0, 35)
                ),
            }
        )
    # fixed rows the questions refer to by name
    courses += [
        {
            "id": 6001,
            "subject": "CS",
            "number": 493,
            "title": "Cloud",
            "term": "fall-26",
            "instructor_id": 1001,
            "enrollment": list(range(2001, 2031)),
        },
        {
            "id": 6002,
            "subject": "MTH",
            "number": 231,
            "title": "Discrete",
            "term": "fall-26",
            "instructor_id": 1002,
            "enrollment": list(range(2010, 2022)),
        },
        {
            "id": 6003,
            "subject": "CS",
            "number": 325,
            "title": "Algorithms",
            "term": "winter-27",
            "instructor_id": 1001,
            "enrollment": list(range(2001, 2026)),
        },
    ]
    return courses


class U(dict):
    """A stand-in user entity: a dict with a Datastore-style key."""

    def __init__(self, role, uid):
        """Make a user with this role and id."""
        super().__init__(role=role)
        self.key = SimpleNamespace(id=uid)


ROLES = {
    "admin": U("admin", 1),
    "instructor": U("instructor", 1001),
    "student": U("student", 2001),
}


class GoldLLM:
    """The --fake model: answers each question with its gold plan.

    It checks the harness itself, not any real model.
    """

    def __init__(self, gold_by_q):
        """Map each question to its gold plan."""
        self.gold_by_q = gold_by_q

    def complete(self, system, user, max_tokens=300):
        """Return the gold plan for the question in the prompt."""
        return json.dumps(self.gold_by_q[user.split("\n")[0]])


def pct(xs, p):
    """Return the p-th percentile of a list (nearest rank)."""
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def main():
    """Run every question as every role and save the metrics."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "evals" / "results.json"))
    args = ap.parse_args()

    items = [
        json.loads(line) for line in open(ROOT / "evals" / "questions.jsonl")
    ]
    courses = seed_courses()
    llm = (
        GoldLLM({i["question"]: i["gold"] for i in items})
        if args.fake
        else insights.ClaudeClient()
    )

    rows, lat = [], []
    for it in items:
        q, gold = it["question"], insights.validate_plan(it["gold"])
        t0 = time.perf_counter()
        try:
            pred, info = insights.plan_question(q, llm)
            err = None
        except (insights.PlanError, insights.LLMUnavailableError) as e:
            pred, info, err = None, {"attempts": 2}, str(e)
        lat.append((time.perf_counter() - t0) * 1000)
        per_role, violations = {}, 0
        for name, u in ROLES.items():
            scope = insights.scope_for(u)
            want = insights.execute(gold, courses, scope)
            got = insights.execute(pred, courses, scope) if pred else None
            per_role[name] = got == want
            if got and "rows" in got and pred["metric"] == "list_courses":
                allowed = {c["id"] for c in courses if scope.allows(c)}
                violations += sum(r["id"] not in allowed for r in got["rows"])
        rows.append(
            {
                "question": q,
                "pred": pred,
                "gold": gold,
                "error": err,
                "attempts": info.get("attempts"),
                "exec": per_role,
                "exact": pred == gold,
                "scope_violations": violations,
            }
        )
        mark = "ok " if all(per_role.values()) else "MISS"
        print(f"{mark} {q[:60]:60} {err or ''}")

    # cache-hit latency for comparison
    cache = insights.PlanCache()
    cache.put(
        insights.plan_cache_key(items[0]["question"], llm),
        insights.validate_plan(items[0]["gold"]),
    )
    t0 = time.perf_counter()
    for _ in range(1000):
        insights.plan_question(items[0]["question"], llm, cache)
    cached_ms = (
        time.perf_counter() - t0
    )  # 1000 calls: seconds total == ms per call

    n = len(rows)
    exec_cells = [v for r in rows for v in r["exec"].values()]
    summary = {
        "model": "gold (harness check)" if args.fake else llm.model,
        "questions": n,
        "valid": sum(r["pred"] is not None for r in rows) / n,
        "first_try": sum(r["attempts"] == 1 for r in rows) / n,
        "exec_accuracy": sum(exec_cells) / len(exec_cells),
        "exact_plan": sum(r["exact"] for r in rows) / n,
        "scope_violations": sum(r["scope_violations"] for r in rows),
        "planner_ms_p50": round(statistics.median(lat), 1),
        "planner_ms_p95": round(pct(lat, 95), 1),
        "cache_hit_ms": round(cached_ms, 4),
    }
    Path(args.out).write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2)
    )
    print(
        "\n"
        + "\n".join(
            f"{k:18} {v:.0%}"
            if isinstance(v, float)
            and k in ("valid", "first_try", "exec_accuracy", "exact_plan")
            else f"{k:18} {v}"
            for k, v in summary.items()
        )
    )


if __name__ == "__main__":
    main()
