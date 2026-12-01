"""Random prerequisite graphs and an exhaustive planning oracle.

- random_case(seed): a random prerequisite DAG ("or" groups, co-requisites,
  1-5 units, limited seasons) plus settings, finished courses and targets.
  Same seed -> same case, so a failure replays.
- Prerequisites point only to earlier courses -> acyclic by construction.
- Random settings can make a case impossible (a 5-unit course under a
  4-unit cap, a summer-only course with summers off) -> the "infeasible"
  path is also tested.
- optimal_terms: tries every valid subset in every term -> the true
  minimum, or None within the horizon. Exponential; small cases only.
"""

from __future__ import annotations

import random
from functools import cache

from tarpaulin.catalog import SEASONS, build_catalog
from tarpaulin.planner import Settings, allowed_terms


def random_catalog_raw(rng: random.Random, n: int) -> dict:
    """Build raw data for a random catalog of n courses."""
    codes = [f"XX {100 + 100 * min(3, i * 4 // n) + i:03d}" for i in range(n)]
    courses = []
    for i, code in enumerate(codes):
        groups = []
        if i:
            for _ in range(rng.choice([0, 0, 1, 1, 2, 3])):
                k = rng.choice([1, 1, 1, 2])
                opts = sorted(set(rng.sample(codes[:i], min(k, i))))
                groups.append(
                    {"any_of": opts, "concurrent_ok": rng.random() < 0.1}
                )
        offered = (
            list(SEASONS)
            if rng.random() < 0.5
            else sorted(
                rng.sample(SEASONS, rng.randint(1, 3)), key=SEASONS.index
            )
        )
        courses.append(
            {
                "code": code,
                "units": rng.choice([1, 2, 3, 4, 4, 4, 5]),
                "prereqs": groups,
                "offered": offered,
                "difficulty": rng.randint(1, 4),
            }
        )
    return {"name": "random", "courses": courses}


def random_case(seed: int, n_min: int = 4, n_max: int = 18):
    """Build one random planning case.

    Returns:
        (catalog, completed, targets, settings).
    """
    rng = random.Random(seed)
    n = rng.randint(n_min, n_max)
    cat = build_catalog(random_catalog_raw(rng, n))
    codes = sorted(cat.courses)
    completed = set(rng.sample(codes, rng.randint(0, n // 4)))
    targets = set(rng.sample(codes, rng.randint(max(1, n // 3), n)))
    max_units = rng.choice([4, 6, 8, 10, 12, 16])
    light = rng.sample(["fall", "winter", "spring"], rng.choice([0, 0, 1]))
    settings = Settings(
        start_term=f"{rng.choice(SEASONS)}-{rng.randint(24, 28)}",
        max_units=max_units,
        light_terms=tuple(light),
        light_units=min(max_units, rng.choice([4, 6, 8])),
        skip_summer=rng.random() < 0.6,
        max_difficulty=rng.choice([None, None, None, 6, 10]),
    )
    return cat, completed, targets, settings


def optimal_terms(
    cat,
    needed: set[str],
    completed: set[str],
    settings: Settings,
    horizon: int = 16,
) -> int | None:
    """Return the true minimum number of terms to finish `needed`.

    Exhaustive search over which subset to take each term.

    Returns:
        the minimum, or None if it cannot be done within the horizon.
    """
    seq = allowed_terms(settings, horizon)
    needed = frozenset(needed)

    def valid_subsets(done: frozenset, term: str):
        season, cap = term.split("-")[0], settings.unit_cap(term)
        avail = [c for c in sorted(needed - done) if season in cat[c].offered]
        out = []
        for mask in range(1, 1 << len(avail)):
            sub = {avail[i] for i in range(len(avail)) if mask >> i & 1}
            if sum(cat[c].units for c in sub) > cap:
                continue
            if (
                settings.max_difficulty
                and sum(cat[c].difficulty for c in sub)
                > settings.max_difficulty
            ):
                continue
            ok = all(
                any(
                    o in done
                    or o in completed
                    or (g.concurrent_ok and o in sub)
                    for o in g.any_of
                )
                for c in sub
                for g in cat[c].prereqs
            )
            if ok:
                out.append(frozenset(sub))
        return out

    @cache
    def best(i: int, done: frozenset) -> float:
        if needed <= done:
            return i
        if i >= len(seq):
            return float("inf")
        result = best(i + 1, done)  # take nothing this term
        for sub in valid_subsets(done, seq[i]):
            result = min(result, best(i + 1, done | sub))
        return result

    r = best(0, frozenset())
    return None if r == float("inf") else int(r)
