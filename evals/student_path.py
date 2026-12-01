"""Compare a student's actual course path with the planner's plan.

- check_plan on the real path -> where it breaks this catalog's
  prerequisites (usually the catalog data, not the student, is off).
- Terms taken vs the planner's plan and lower bound for the same courses
  and unit limit.
- --every-term ignores seasonal offerings (Ecampus runs most courses
  every term).
- evals/student_path.json is gitignored; copy student_path.example.json.

    python -m evals.student_path evals/student_path.json [--every-term]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tarpaulin import catalog, planner  # noqa: E402
from tarpaulin.catalog import SEASONS, term_index  # noqa: E402


def main():
    """Read the path, check it, and print the comparison."""
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--every-term", action="store_true")
    args = ap.parse_args()
    data = json.load(open(args.path))
    cat = catalog.load_default()
    if args.every_term:
        cat = catalog.Catalog(
            {c: replace(v, offered=SEASONS) for c, v in cat.courses.items()},
            cat.programs,
            cat.name,
        )
    history = sorted(data["terms"].items(), key=lambda kv: term_index(kv[0]))
    taken = [catalog.normalize_code(c) for _, cs in history for c in cs]
    unknown = sorted({c for c in taken if c not in cat})
    known = {c for c in taken if c in cat}
    start = history[0][0]
    settings = planner.Settings(
        start_term=start,
        max_units=data.get("max_units", 12),
        light_units=min(8, data.get("max_units", 12)),
        skip_summer=data.get("skip_summer", True),
    )

    actual_terms = [
        {
            "term": t,
            "courses": [
                catalog.normalize_code(c)
                for c in cs
                if catalog.normalize_code(c) in cat
            ],
        }
        for t, cs in history
    ]
    real_settings = replace(settings, max_units=20, skip_summer=False)
    problems = planner.check_plan(
        cat, actual_terms, set(), known, real_settings
    )
    seq = planner.allowed_terms(replace(settings, skip_summer=False), 60)
    actual_count = seq.index(history[-1][0]) + 1

    plan = planner.make_plan(cat, known, set(), settings)
    print(
        json.dumps(
            {
                "courses_compared": len(known),
                "not_in_catalog": unknown,
                "your_path_vs_catalog_rules": problems or "matches",
                "your_terms (calendar, incl. summers)": actual_count,
                "planner_terms": plan.term_count,
                "planner_status": plan.status,
                "planner_added_prereqs": plan.added_prereqs,
                "lower_bound_terms": plan.lower_bound_terms,
                "planner_plan": {
                    t["term"]: [c["code"] for c in t["courses"]]
                    for t in plan.public()["terms"]
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
