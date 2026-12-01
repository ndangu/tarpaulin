"""Planning quality evaluation against exact solutions and bounds.

- No AI and fixed seeds -> anyone can rerun it and get the same counts.
- validity: random cases planned and re-checked; checker violations must
  be 0.
- optimality: small cases (4-9 courses) against exhaustive search, and
  every "infeasible" answer confirmed there.
- latency: the OSU sample catalog and 100-course random catalogs.
- Writes evals/results/planner_quality.json.

    python -m evals.planner_quality
    python -m evals.planner_quality --cases 20000 --small 3000
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import time

from evals.catalog_gen import optimal_terms, random_case, random_catalog_raw
from tarpaulin import catalog, planner
from tarpaulin.planner import (
    PlanConflictError,
    Settings,
    check_plan,
    make_plan,
)


def pct(a, b):
    """Return a/b as a percentage with one decimal, or None if b is 0."""
    return round(100 * a / b, 1) if b else None


def validity(n_cases: int, seed0: int) -> dict:
    """Plan random cases and count plans the checker rejects."""
    made = infeasible = conflict = violations = at_bound = 0
    sizes = []
    for seed in range(seed0, seed0 + n_cases):
        cat, completed, targets, s = random_case(seed)
        try:
            p = make_plan(cat, targets, completed, s)
        except PlanConflictError:
            conflict += 1
            continue
        if p.status == "infeasible":
            infeasible += 1
            continue
        made += 1
        sizes.append(len(p.placed))
        if check_plan(cat, p.terms, completed, targets, s):
            violations += 1
        at_bound += p.term_count == p.lower_bound_terms
    return {
        "cases": n_cases,
        "plans_made": made,
        "infeasible": infeasible,
        "conflicts": conflict,
        "checker_violations": violations,
        "at_lower_bound_pct": pct(at_bound, made),
        "courses_per_plan_median": statistics.median(sizes) if sizes else 0,
    }


def optimality(n_cases: int, seed0: int) -> dict:
    """Compare plans on small cases with the exhaustive optimum."""
    compared = optimal = infeasible_checked = infeasible_confirmed = 0
    gaps = []
    for seed in range(seed0, seed0 + n_cases):
        cat, completed, targets, s = random_case(seed, n_min=4, n_max=9)
        try:
            p = make_plan(cat, targets, completed, s)
        except PlanConflictError:
            continue
        if p.status == "infeasible":
            infeasible_checked += 1
            needed, _ = planner.needed_courses(
                cat, targets - completed, completed
            )
            infeasible_confirmed += (
                optimal_terms(cat, needed, completed, s, horizon=14) is None
            )
            continue
        if not p.placed:
            continue
        best = optimal_terms(
            cat, set(p.placed), completed, s, horizon=p.term_count + 1
        )
        compared += 1
        optimal += best == p.term_count
        gaps.append(p.term_count - best)
    return {
        "cases_compared": compared,
        "optimal_pct": pct(optimal, compared),
        "max_gap_terms": max(gaps, default=0),
        "mean_gap_terms": round(statistics.mean(gaps), 3) if gaps else 0,
        "infeasible_checked": infeasible_checked,
        "infeasible_confirmed": infeasible_confirmed,
    }


def latency(runs: int) -> dict:
    """Time planning on the sample catalog and on 100-course catalogs."""
    cat = catalog.load_default()
    core = planner.plan_targets(cat, "example-core")
    s = Settings(start_term="fall-26")
    osu = []
    for _ in range(runs):
        t = time.perf_counter()
        make_plan(cat, core, set(), s)
        osu.append((time.perf_counter() - t) * 1000)
    rng = random.Random(7)
    big = []
    for _ in range(max(50, runs // 10)):
        bcat = catalog.build_catalog(random_catalog_raw(rng, 100))
        targets = set(rng.sample(sorted(bcat.courses), 60))
        t = time.perf_counter()
        make_plan(
            bcat,
            targets,
            set(),
            Settings(start_term="fall-26", max_units=16, skip_summer=False),
        )
        big.append((time.perf_counter() - t) * 1000)

    def q(xs, p):
        return round(statistics.quantiles(xs, n=100)[p - 1], 2)

    return {
        "osu_catalog_ms": {"p50": q(osu, 50), "p95": q(osu, 95), "runs": runs},
        "random_100_course_ms": {
            "p50": q(big, 50),
            "p95": q(big, 95),
            "runs": len(big),
        },
    }


def main():
    """Run every measurement and save the results as JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=5000)
    ap.add_argument("--small", type=int, default=1000)
    ap.add_argument("--runs", type=int, default=1000)
    args = ap.parse_args()
    out = {
        "validity": validity(args.cases, 1_000_000),
        "optimality_small": optimality(args.small, 2_000_000),
        "latency": latency(args.runs),
    }
    os.makedirs("evals/results", exist_ok=True)
    with open("evals/results/planner_quality.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
