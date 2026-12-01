"""API evaluation replay and model call savings by cache layer.

- Schedule (mine, not real traffic): 30 questions x admin, instructor
  and student, then 40 goals from one student; all of it twice.
- Run once with NoCache (stores nothing), once with the real caches ->
  calls per step, hit rate, prompt characters not sent, hit cost.
- The fake model always passes validation; a real model's rejected
  answers are not cached, so its hit rates can be lower.
- Characters are not tokens; --real adds ClaudeClient.usage.

    python -m evals.cache_replay                            # fake model
    ANTHROPIC_API_KEY=... python -m evals.cache_replay --real
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import main  # noqa: E402
from evals.run_eval import seed_courses  # noqa: E402
from tarpaulin import insights, llm_cache, planner_ai  # noqa: E402
from tests.fake_datastore import (  # noqa: E402
    Entity,
    FakeClient,
    PropertyFilter,
)


STEPS = ("plan", "summary", "settings", "explain")
START = "fall-26"
USERS = (("admin", "admin", 1), ("inst", "instructor", 1001))
STUDENT = ("stu", "student", 2001)  # in seed_courses' enrollment range


class FakeModel:
    """Answers each AI step with an answer that passes validation."""

    model = "fake-gold"

    def __init__(self, plans: dict, settings: dict):
        """Map each question to its gold plan, each goal to its settings."""
        self.plans, self.settings = plans, settings

    def complete(self, system, user, max_tokens=300):
        """Return a valid answer for whichever step sent the prompt."""
        if system == insights.PLANNER_SYSTEM:
            return json.dumps(self.plans[user.split("\n")[0]])
        if system == insights.SUMMARY_SYSTEM:
            matched = json.loads(user)["result"]["matched"]
            return f"That matched {matched} courses."
        if system == planner_ai.EXPLAIN_SYSTEM:
            return planner_ai.template_explanation(json.loads(user))
        return json.dumps(self.settings[user.split("\n\n")[0]])


class Counting:
    """Wraps a model client and counts calls and prompt size per step."""

    def __init__(self, inner):
        """Wrap `inner`, keeping its model name for the cache keys."""
        self.inner, self.model = inner, inner.model
        self.calls, self.chars = Counter(), Counter()

    def complete(self, system, user, max_tokens=300):
        """Count the call, then pass it through."""
        step = {
            insights.PLANNER_SYSTEM: "plan",
            insights.SUMMARY_SYSTEM: "summary",
            planner_ai.EXPLAIN_SYSTEM: "explain",
        }.get(system, "settings")
        self.calls[step] += 1
        self.chars[step] += len(system) + len(user)
        return self.inner.complete(system, user, max_tokens)


class NoCache(llm_cache.LRUCache):
    """A cache that never stores anything: the no-cache baseline."""

    def put(self, key, value):
        """Drop the value."""


def set_caches(cls) -> dict:
    """Give main.py fresh caches of this class; return them by step."""
    caches = {
        "plan": insights.PlanCache() if cls is None else cls(),
        "summary": cls() if cls else llm_cache.LRUCache(),
        "settings": cls() if cls else llm_cache.LRUCache(),
        "explain": cls() if cls else llm_cache.LRUCache(),
    }
    main._plan_cache = caches["plan"]
    main._summary_cache = caches["summary"]
    main._settings_cache = caches["settings"]
    main._explain_cache = caches["explain"]
    return caches


def build_app():
    """Seed a fake Datastore and stub the token check; return a client."""
    db = FakeClient()
    main.db_client = lambda: db
    main.datastore.Entity = Entity
    main.PropertyFilter = PropertyFilter
    main.verify_jwt = lambda req: {
        "sub": req.headers["Authorization"].split(":", 1)[1]
    }
    for sub, role, uid in (*USERS, STUDENT):
        u = Entity(key=db.key(main.USERS, uid))
        u.update({"sub": sub, "role": role})
        db.put(u)
    for c in seed_courses():
        e = Entity(key=db.key(main.COURSES, c["id"]))
        e.update({k: v for k, v in c.items() if k != "id"})
        db.put(e)
    return main.app.test_client()


def replay(client, questions, goals, counting) -> tuple[Counter, dict]:
    """Send the whole schedule once.

    Returns:
        (response status counts, model calls per step after visit 1).
    """
    statuses, first_visit = Counter(), {}
    for visit in (1, 2):
        for q in questions:
            for sub, _, _ in (*USERS, STUDENT):
                r = client.post(
                    "/insights/ask",
                    json={"question": q},
                    headers={"Authorization": f"Bearer x:{sub}"},
                )
                statuses[f"insights {r.status_code}"] += 1
        for g in goals:
            r = client.post(
                "/planner/plan",
                json={"goals": g, "start_term": START, "completed": []},
                headers={"Authorization": f"Bearer x:{STUDENT[0]}"},
            )
            statuses[f"planner {r.status_code}"] += 1
        if visit == 1:
            first_visit = dict(counting.calls)
    return statuses, first_visit


def lookup_us(n: int = 20000) -> dict:
    """Time a cache hit (key hash plus lookup) in microseconds."""
    llm = FakeModel({}, {})
    cache = insights.PlanCache()
    question = "Top 5 courses by enrollment?"
    cache.put(insights.plan_cache_key(question, llm), {"metric": "x"})
    t0 = time.perf_counter()
    for _ in range(n):
        cache.get(insights.plan_cache_key(question, llm))
    plan_hit = (time.perf_counter() - t0) / n * 1e6
    return {"plan_hit_us": round(plan_hit, 1)}


def main_cli():
    """Run the schedule with and without caches and save the counts."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    args = ap.parse_args()
    questions = [
        json.loads(line) for line in open(ROOT / "evals" / "questions.jsonl")
    ]
    cases = [
        json.loads(line)
        for line in open(ROOT / "evals" / "planner_goals.jsonl")
        if line.strip()
    ]
    inner = (
        insights.ClaudeClient(timeout=20)
        if args.real
        else FakeModel(
            {q["question"]: q["gold"] for q in questions},
            {c["goals"]: c["gold"] for c in cases},
        )
    )
    client = build_app()
    runs = {}
    for label, cls in (("no_cache", NoCache), ("cache", None)):
        counting = Counting(inner)
        main.insights_llm = lambda c=counting: c
        caches = set_caches(cls)
        statuses, first_visit = replay(
            client,
            [q["question"] for q in questions],
            [c["goals"] for c in cases],
            counting,
        )
        runs[label] = {
            "calls": dict(counting.calls),
            "first_visit_calls": first_visit,
            "chars": dict(counting.chars),
            "statuses": dict(statuses),
            "cache_stats": {k: v.stats() for k, v in caches.items()},
        }
    steps = {}
    for step in STEPS:
        before = runs["no_cache"]["calls"].get(step, 0)
        after = runs["cache"]["calls"].get(step, 0)
        steps[step] = {
            "calls_without_cache": before,
            "calls_with_cache": after,
            "calls_avoided": before - after,
            "first_visit_without_cache": runs["no_cache"][
                "first_visit_calls"
            ].get(step, 0),
            "first_visit_with_cache": runs["cache"]["first_visit_calls"].get(
                step, 0
            ),
            "hit_rate": runs["cache"]["cache_stats"][step]["hit_rate"],
            "prompt_chars_not_sent": runs["no_cache"]["chars"].get(step, 0)
            - runs["cache"]["chars"].get(step, 0),
        }
    total_before = sum(s["calls_without_cache"] for s in steps.values())
    total_after = sum(s["calls_with_cache"] for s in steps.values())
    summary = {
        "model": inner.model,
        "schedule": "30 questions x 3 roles x 2 visits; 40 goals x 2 visits",
        "statuses": runs["cache"]["statuses"],
        "steps": steps,
        "total_calls_without_cache": total_before,
        "total_calls_with_cache": total_after,
        "lookup": lookup_us(),
    }
    if args.real:
        summary["usage_both_runs"] = inner.usage
    out = ROOT / "evals" / "results"
    out.mkdir(exist_ok=True)
    name = "cache_replay_model.json" if args.real else "cache_replay.json"
    (out / name).write_text(json.dumps(summary, indent=2) + "\n")
    print(f"model {summary['model']}; {summary['schedule']}")
    print(f"statuses {summary['statuses']}")
    print(
        f"{'step':10} {'no cache':>9} {'cache':>6} {'visit 1':>9} "
        f"{'hit rate':>9} chars not sent"
    )
    for step, s in steps.items():
        visit1 = (
            f"{s['first_visit_without_cache']}->{s['first_visit_with_cache']}"
        )
        print(
            f"{step:10} {s['calls_without_cache']:9} "
            f"{s['calls_with_cache']:6} {visit1:>9} "
            f"{s['hit_rate']!s:>9} {s['prompt_chars_not_sent']}"
        )
    print(f"total      {total_before:9} {total_after:6}")
    print(f"cache hit lookup: {summary['lookup']['plan_hit_us']} us")


if __name__ == "__main__":
    main_cli()
