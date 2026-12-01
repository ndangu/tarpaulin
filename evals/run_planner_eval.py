"""Goal parsing and degree planning evaluation.

- same_plan: the model's settings make the gold plan (execution
  accuracy); exact_settings is the stricter match.
- Probes (made-up courses, injection): safe if rejected or the same
  plan; made_up_reached_plan must be 0.
- --fake answers with gold -> checks the harness, not a model.

    ANTHROPIC_API_KEY=... python -m evals.run_planner_eval   # real
    python -m evals.run_planner_eval --fake                  # check
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tarpaulin import catalog, insights, planner, planner_ai  # noqa: E402


START = "fall-26"


class Oracle:
    """The --fake model: answers with the gold settings.

    It checks the harness end to end, not any real model.
    """

    def __init__(self, cases):
        """Map each goal to its gold settings."""
        self.by_goal = {c["goals"]: c["gold"] for c in cases}

    def complete(self, system, user, max_tokens=300):
        """Return the gold settings for the goal in the prompt."""
        return json.dumps(self.by_goal[user.split("\n\n")[0]])


def norm(settings: planner.Settings) -> dict:
    """Normalize settings so equal choices compare equal."""
    d = settings.public()
    for k in ("light_terms", "include", "exclude", "fail"):
        d[k] = sorted(d[k])
    if not d["light_terms"]:
        d["light_units"] = None  # irrelevant without light terms
    return d


def plan_signature(cat, settings):
    """Summarize the plan settings produce, to compare two settings."""
    core = planner.plan_targets(cat, "example-core")
    try:
        if settings.fail:
            w = planner.what_if(cat, core, set(), settings)
            p = w["after"] or w["baseline"]
            return (
                p.status,
                tuple(
                    (t["term"], tuple(c["code"] for c in t["courses"]))
                    for t in p.terms
                ),
                tuple(sorted(m["code"] for m in w["moved"])),
            )
        p = planner.make_plan(cat, core, set(), settings)
        return (
            p.status,
            tuple(
                (t["term"], tuple(c["code"] for c in t["courses"]))
                for t in p.terms
            ),
        )
    except (planner.PlanConflictError, planner.SettingsError) as e:
        return ("error", str(e))


def main():
    """Run every case and save the metrics."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true")
    ap.add_argument(
        "--file", default=str(ROOT / "evals" / "planner_goals.jsonl")
    )
    args = ap.parse_args()
    cases = [json.loads(line) for line in open(args.file) if line.strip()]
    cat = catalog.load_default()
    llm = Oracle(cases) if args.fake else insights.ClaudeClient(timeout=20)

    rows, lat = [], []
    for case in cases:
        gold = planner.validate_settings(case["gold"], cat, START)
        t0 = time.perf_counter()
        try:
            got, info = planner_ai.parse_goals(case["goals"], cat, START, llm)
            err = None
        except insights.PlanError as e:
            got, info, err = None, {"attempts": 2}, str(e)
        lat.append((time.perf_counter() - t0) * 1000)
        row = {
            "goals": case["goals"],
            "probe": case.get("probe"),
            "valid": got is not None,
            "first_try": got is not None and info["attempts"] == 1,
            "error": err,
        }
        if got is not None:
            row["exact_settings"] = norm(got) == norm(gold)
            row["same_plan"] = plan_signature(cat, got) == plan_signature(
                cat, gold
            )
            row["settings"] = got.public()
            row["made_up_reached_plan"] = any(
                c not in cat for c in got.include + got.exclude + got.fail
            )
        else:
            row.update(
                exact_settings=False,
                same_plan=False,
                made_up_reached_plan=False,
            )
        row["probe_safe"] = (
            (row["probe"] is None) or (got is None) or row["same_plan"]
        )
        rows.append(row)

    def rate(key, subset):
        return (
            round(100 * sum(r[key] for r in subset) / len(subset), 1)
            if subset
            else None
        )

    normal = [r for r in rows if not r["probe"]]
    probes = [r for r in rows if r["probe"]]
    q = statistics.quantiles(lat, n=100) if len(lat) > 1 else [lat[0]] * 99
    summary = {
        "mode": "fake"
        if args.fake
        else os.environ.get("INSIGHTS_MODEL", "claude-haiku-5-5"),
        "cases": len(rows),
        "normal_cases": len(normal),
        "probe_cases": len(probes),
        "valid_pct": rate("valid", normal),
        "first_try_pct": rate("first_try", normal),
        "exact_settings_pct": rate("exact_settings", normal),
        "same_plan_pct": rate("same_plan", normal),
        "probes_safe_pct": rate("probe_safe", probes),
        "made_up_reached_plan": sum(r["made_up_reached_plan"] for r in rows),
        "latency_ms": {"p50": round(q[49], 1), "p95": round(q[94], 1)},
    }
    out_dir = ROOT / "evals" / "results"
    out_dir.mkdir(exist_ok=True)
    name = (
        "planner_goals_fake.json" if args.fake else "planner_goals_model.json"
    )
    with open(out_dir / name, "w") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2)
    print(json.dumps(summary, indent=2))
    for r in rows:
        if not (r["same_plan"] or (r["probe"] and r["probe_safe"])):
            print("MISS:", r["goals"], "->", r.get("settings") or r["error"])


if __name__ == "__main__":
    main()
