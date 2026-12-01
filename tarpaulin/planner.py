"""Deterministic degree scheduling, lower bounds, and plan validation.

Flow (make_plan):
1. needed_courses: the targets plus missing prerequisites; an open "or"
   group takes the option that adds the fewest new courses.
2. _schedule: walk forward term by term and place, highest rank first,
   each course that is offered that season, fits the unit and difficulty
   caps, and has every group met by an earlier term (or this one, if
   concurrent_ok).
3. Rank (chain_info) is recomputed every term -> once an "or" group is
   met, its other options stop counting as blockers.
4. Each rule in RANKINGS is tried; the plan with the fewest terms wins,
   stopping early when one reaches the lower bound.
5. _reason records why each course sits in its term -> the only facts
   the AI explanation may use.

Design:
- lower_bound = max(prerequisite chain bound, unit bound) -> a plan at
  the bound is provably optimal, so plan quality is measurable.
- Unschedulable requests return status "infeasible" with diagnosed
  constraints; plans beyond the deadline return "late" with the reason.
- check_plan independently verifies scheduling constraints without using
  the scheduler's implementation.
- validate_settings: SETTINGS_KEYS allow-list, ranges, catalog codes ->
  one gate for structured settings and the model's settings.
- what_if: fail the listed courses in their planned term, replan from
  the next term, report what moved and by how many terms.
- No AI in this file. MAX_TERMS = 40 caps any plan.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cache

from tarpaulin.catalog import (
    SEASONS,
    Catalog,
    next_term,
    normalize_code,
    parse_term,
    season_of,
    term_index,
)


MAX_TERMS = 40  # hard stop: no plan runs longer than 10 years of terms


class SettingsError(ValueError):
    """Raised when planning settings fail catalog or range validation.

    The message goes back to the model once, as its repair hint.
    """


class PlanConflictError(ValueError):
    """Raised when required courses conflict with planning constraints."""


# ----------------------------------------------------------------------
# SETTINGS: THE ALLOW-LIST SHARED BY THE STRUCTURED API AND THE AI LAYER
# ----------------------------------------------------------------------
SETTINGS_KEYS = {
    "max_units",
    "light_terms",
    "light_units",
    "skip_summer",
    "end_term",
    "include",
    "exclude",
    "max_difficulty",
    "fail",
}


@dataclass(frozen=True)
class Settings:
    """A student's planning settings, validated against the catalog.

    Attributes:
        start_term: the first term to plan, like "fall-26".
        max_units: units per term, 4-20.
        light_terms: seasons with the lighter limit.
        light_units: the unit limit in light terms.
        skip_summer: True to leave summers empty.
        end_term: the term to finish by; None for no deadline.
        include: extra courses to take.
        exclude: courses to avoid when an "or" group allows it.
        max_difficulty: total difficulty per term; None for no cap.
        fail: courses to treat as failed, for a what-if.
    """

    start_term: str
    max_units: int = 12
    light_terms: tuple[str, ...] = ()
    light_units: int = 8
    skip_summer: bool = True
    end_term: str | None = None
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    max_difficulty: int | None = None
    fail: tuple[str, ...] = ()

    def unit_cap(self, term: str) -> int:
        """Return the unit limit for a term."""
        return (
            self.light_units
            if season_of(term) in self.light_terms
            else self.max_units
        )

    def allowed(self, term: str) -> bool:
        """Return whether courses may be planned in this term."""
        return not (self.skip_summer and season_of(term) == "summer")

    def public(self) -> dict:
        """Convert the settings to JSON."""
        return {
            "start_term": self.start_term,
            "max_units": self.max_units,
            "light_terms": list(self.light_terms),
            "light_units": self.light_units,
            "skip_summer": self.skip_summer,
            "end_term": self.end_term,
            "include": list(self.include),
            "exclude": list(self.exclude),
            "max_difficulty": self.max_difficulty,
            "fail": list(self.fail),
        }


def _int_in(raw, key, lo, hi, default):
    """Read an integer setting and check its range.

    Raises:
        SettingsError: If it is not an integer from lo to hi.
    """
    v = raw.get(key, default)
    if v is None and default is None:
        return None
    if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
        raise SettingsError(f"{key} must be an integer {lo}..{hi}")
    return v


def _codes(raw, key, cat: Catalog) -> tuple[str, ...]:
    """Read a list of course codes and check each is in the catalog.

    Raises:
        SettingsError: If it is not a list of strings, a code is unknown,
            or there are more than 30.
    """
    v = raw.get(key) or []
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        raise SettingsError(f"{key} must be a list of course codes")
    codes = tuple(dict.fromkeys(normalize_code(x) for x in v))
    unknown = [c for c in codes if c not in cat]
    if unknown:
        # grounding: a course the model (or user) made up is rejected, never
        # planned.
        raise SettingsError(f"{key}: not in the catalog: {unknown}")
    if len(codes) > 30:
        raise SettingsError(f"{key}: at most 30 courses")
    return codes


def validate_settings(raw: dict, cat: Catalog, start_term: str) -> Settings:
    """Check raw settings against the allow-list and the catalog.

    Returns:
        the validated Settings.

    Raises:
        SettingsError: on an unknown key, a bad value, or a course that
            is not in the catalog.
    """
    if not isinstance(raw, dict):
        raise SettingsError("settings must be a JSON object")
    unknown = set(raw) - SETTINGS_KEYS
    if unknown:
        raise SettingsError(f"unknown keys: {sorted(unknown)}")
    max_units = _int_in(raw, "max_units", 4, 20, 12)
    light_units = _int_in(raw, "light_units", 4, 20, min(8, max_units))
    if light_units > max_units:
        raise SettingsError("light_units can't be more than max_units")
    light = raw.get("light_terms") or []
    if not isinstance(light, list) or any(s not in SEASONS for s in light):
        raise SettingsError(
            f"light_terms must be a list of seasons {list(SEASONS)}"
        )
    skip = raw.get("skip_summer", True)
    if not isinstance(skip, bool):
        raise SettingsError("skip_summer must be true or false")
    end = raw.get("end_term")
    if end is not None:
        try:
            parse_term(end)
        except ValueError as e:
            raise SettingsError(f"end_term: {e}") from e
        if term_index(end) < term_index(start_term):
            raise SettingsError("end_term is before the start term")
    include, exclude = _codes(raw, "include", cat), _codes(raw, "exclude", cat)
    if set(include) & set(exclude):
        both = sorted(set(include) & set(exclude))
        raise SettingsError(f"courses both included and excluded: {both}")
    return Settings(
        start_term=start_term,
        max_units=max_units,
        light_terms=tuple(dict.fromkeys(light)),
        light_units=light_units,
        skip_summer=skip,
        end_term=end,
        include=include,
        exclude=exclude,
        max_difficulty=_int_in(raw, "max_difficulty", 1, 40, None),
        fail=_codes(raw, "fail", cat),
    )


# ----------------------------------------------------------------------
# STEP 1: WHAT STILL NEEDS TO BE TAKEN
# ----------------------------------------------------------------------
def needed_courses(
    cat: Catalog,
    targets: set[str],
    completed: set[str],
    exclude: set[str] = frozenset(),
) -> tuple[set[str], dict[str, str]]:
    """Return the targets plus any missing prerequisites.

    For an "or" group with nothing finished or planned yet, pick the option
    that adds the fewest new courses.

    Returns:
        (needed, added), where added maps each added course to the course
        that needs it.

    Raises:
        PlanConflictError: If a needed course is excluded, or every option
            of a group is.
    """
    needed = set(targets) - completed
    added: dict[str, str] = {}

    def cost(code, have, seen=()):
        if code in have or code in seen:
            return 0
        seen = seen + (code,)
        total = 1
        for g in cat[code].prereqs:
            if any(o in have for o in g.any_of):
                continue
            total += (
                min(cost(o, have, seen) for o in g.any_of if o not in exclude)
                if any(o not in exclude for o in g.any_of)
                else 10**6
            )
        return total

    queue = sorted(needed, reverse=True)
    while queue:
        code = queue.pop()
        for g in cat[code].prereqs:
            have = completed | needed
            if any(o in have for o in g.any_of):
                continue
            options = [o for o in g.any_of if o not in exclude]
            if not options:
                raise PlanConflictError(
                    f"{code} needs one of {list(g.any_of)}, "
                    "but all are excluded"
                )
            best = min(options, key=lambda o: (cost(o, have), o))
            needed.add(best)
            added[best] = code
            queue.append(best)
    blocked = sorted(needed & set(exclude))
    if blocked:
        raise PlanConflictError(f"excluded but required: {blocked}")
    return needed, added


# ----------------------------------------------------------------------
# STEP 2: PRIORITY = LONGEST CHAIN OF NEEDED COURSES THAT DEPENDS ON A COURSE
# ----------------------------------------------------------------------
def chain_info(cat: Catalog, needed: set[str], completed: set[str]):
    """Measure how much each needed course blocks.

    Returns:
        (tail, unlocks): tail[c] is the length of the longest chain of
        needed courses starting at c; unlocks[c] is how many needed
        courses depend on c, directly or indirectly.
    """
    deps = {c: set() for c in needed}  # c -> needed courses that wait on c
    for d in needed:
        for g in cat[d].prereqs:
            if any(o in completed for o in g.any_of):
                continue
            for o in g.any_of:
                if o in needed:
                    deps[o].add((d, g.concurrent_ok))

    @cache
    def tail(c):
        best = 1
        for d, concurrent in deps[c]:
            best = max(best, tail(d) + (0 if concurrent else 1))
        return best

    @cache
    def below(c):
        out = set()
        for d, _ in deps[c]:
            out.add(d)
            out |= below(d)
        return frozenset(out)

    return {c: tail(c) for c in needed}, {c: len(below(c)) for c in needed}


# ----------------------------------------------------------------------
# STEP 5: LOWER BOUND ON THE NUMBER OF TERMS
# ----------------------------------------------------------------------


# the chain part ignores unit limits and the units part ignores
# prerequisites; any real plan needs at least both
def allowed_terms(settings: Settings, n: int) -> list[str]:
    """Return the first n terms, from the start, that allow courses."""
    out, t = [], settings.start_term
    while len(out) < n:
        if settings.allowed(t):
            out.append(t)
        t = next_term(t)
    return out


def lower_bound(
    cat: Catalog, needed: set[str], completed: set[str], settings: Settings
) -> int:
    """Fewest allowed terms ANY plan could use for these courses.

    Chain bound: the earliest term each course could possibly be taken, given
    prerequisites (min over "or" options) and the seasons it is offered, with
    no unit limit. Unit bound: terms needed just to fit the total units under
    each term's cap. The answer is the larger of the two.
    """
    if not needed:
        return 0
    seq = allowed_terms(settings, MAX_TERMS)

    @cache
    def earliest(c) -> int:
        if c in completed:
            return -1
        lo = 0
        for g in cat[c].prereqs:
            opts = [
                earliest(o) + (0 if g.concurrent_ok else 1) for o in g.any_of
            ]
            lo = max(lo, min(opts))
        for i in range(lo, len(seq)):
            if season_of(seq[i]) in cat[c].offered:
                return i
        return 10**6

    chain = max(earliest(c) for c in needed) + 1

    total, units, n = sum(cat[c].units for c in needed), 0, 0
    while units < total and n < len(seq):
        units += settings.unit_cap(seq[n])
        n += 1
    return max(chain, n)


# ----------------------------------------------------------------------
# STEPS 3-4: THE SCHEDULER
# ----------------------------------------------------------------------
@dataclass
class Plan:
    """A finished plan, with the facts the explanation may use.

    Attributes:
        status: "ok", "late" (past the deadline) or "infeasible".
        terms: one entry per term: its courses, units and difficulty.
        reasons: per course, why it landed in its term.
        added_prereqs: prerequisites added for the student, and why.
        lower_bound_terms: the fewest terms any plan could take.
        issues: why an infeasible request cannot be planned.
        ranking: which priority rule produced this plan.
    """

    status: str  # "ok", "late", or "infeasible"
    terms: list[dict] = field(default_factory=list)
    reasons: dict[str, dict] = field(default_factory=dict)
    added_prereqs: dict[str, str] = field(default_factory=dict)
    lower_bound_terms: int = 0
    issues: list[str] = field(default_factory=list)
    targets: list[str] = field(default_factory=list)
    ranking: str = ""

    @property
    def placed(self) -> dict[str, str]:
        """Return each planned course's term."""
        return {c["code"]: t["term"] for t in self.terms for c in t["courses"]}

    @property
    def term_count(self) -> int:
        """Allowed terms from the start through the last term with a course."""
        last = max(
            (i for i, t in enumerate(self.terms) if t["courses"]), default=-1
        )
        return last + 1

    @property
    def finish_term(self) -> str | None:
        """Return the last term with courses, or None."""
        return (
            self.terms[self.term_count - 1]["term"]
            if self.term_count
            else None
        )

    def public(self) -> dict:
        """Convert the plan to JSON."""
        return {
            "status": self.status,
            "finish_term": self.finish_term,
            "term_count": self.term_count,
            "lower_bound_terms": self.lower_bound_terms,
            "at_lower_bound": self.status != "infeasible"
            and self.term_count == self.lower_bound_terms,
            "terms": self.terms[: self.term_count]
            if self.status != "infeasible"
            else self.terms,
            "reasons": self.reasons,
            "added_prereqs": self.added_prereqs,
            "issues": self.issues,
            "targets": self.targets,
            "ranking": self.ranking,
        }


def _group_ok(g, done: set[str], this_term: set[str]) -> bool:
    """Return whether a prerequisite group is satisfied by now."""
    return any(
        o in done or (g.concurrent_ok and o in this_term) for o in g.any_of
    )


def _diagnose(cat, remaining, settings, done) -> list[str]:
    """Explain why the remaining courses can never be placed.

    Shown instead of a fabricated plan.
    """
    seasons = [
        s for s in SEASONS if not (settings.skip_summer and s == "summer")
    ]
    out = []
    for c in sorted(remaining):
        course = cat[c]
        caps = [
            settings.light_units
            if s in settings.light_terms
            else settings.max_units
            for s in seasons
            if s in course.offered
        ]
        if not caps:
            out.append(
                f"{c} is only offered in {list(course.offered)}, which your "
                f"settings skip"
            )
        elif course.units > max(caps):
            out.append(
                f"{c} is {course.units} units, more than your limit of "
                f"{max(caps)} per term"
            )
        elif (
            settings.max_difficulty
            and course.difficulty > settings.max_difficulty
        ):
            out.append(
                f"{c} has difficulty {course.difficulty}, above your "
                f"per-term limit of "
                f"{settings.max_difficulty}"
            )
        else:
            waiting = [
                o
                for g in course.prereqs
                if not _group_ok(g, done, set())
                for o in g.any_of[:1]
            ]
            if waiting:
                out.append(f"{c} is waiting on {', '.join(waiting)}")
    return out


# ranking rules for the greedy scheduler. each is tried; the shortest valid
# plan wins (ties go to the first rule). all of them place a course only when
# it is legal.
RANKINGS = {
    # longest chain of blocked courses first; ties to scarcer courses, because
    # missing a once-a-year course costs a whole year.
    "critical_path": lambda c, cat, tail, unl: (
        -tail[c],
        len(cat[c].offered),
        -unl[c],
        cat[c].level,
        c,
    ),
    "scarce_first": lambda c, cat, tail, unl: (
        len(cat[c].offered),
        -tail[c],
        -unl[c],
        cat[c].level,
        c,
    ),
    "most_unlocks": lambda c, cat, tail, unl: (
        -unl[c],
        -tail[c],
        len(cat[c].offered),
        cat[c].level,
        c,
    ),
    "largest_first": lambda c, cat, tail, unl: (
        -tail[c],
        -cat[c].units,
        len(cat[c].offered),
        c,
    ),
}


def make_plan(
    cat: Catalog, targets: set[str], completed: set[str], settings: Settings
) -> Plan:
    """Build the shortest plan this planner can find.

    Tries each ranking rule and keeps the plan with the fewest terms.

    Returns:
        the plan; its status is "infeasible" when the request cannot be
        met, with the reasons in `issues`.

    Raises:
        PlanConflictError: If settings contradict each other.
    """
    completed = {c for c in completed if c in cat}
    targets = (set(targets) | set(settings.include)) - completed
    needed, added = needed_courses(
        cat, targets, completed, set(settings.exclude)
    )
    bound = lower_bound(cat, needed, completed, settings)

    best = None
    for name in RANKINGS:
        p = _schedule(cat, needed, completed, targets, added, settings, name)
        p.lower_bound_terms = bound
        if (
            best is None
            or (best.status == "infeasible" and p.status != "infeasible")
            or (p.status != "infeasible" and p.term_count < best.term_count)
        ):
            best = p
        if best.status != "infeasible" and best.term_count == bound:
            break  # provably optimal: stop early

    if (
        settings.end_term
        and best.status == "ok"
        and best.finish_term
        and term_index(best.finish_term) > term_index(settings.end_term)
    ):
        best.status = "late"
        earliest = allowed_terms(settings, best.lower_bound_terms)[-1]
        if term_index(earliest) > term_index(settings.end_term):
            best.issues.append(
                f"Can't finish by {settings.end_term}: the prerequisite "
                f"chain and "
                f"unit limit need at least {best.lower_bound_terms} terms "
                f"(earliest finish {earliest})."
            )
        else:
            best.issues.append(
                f"This plan finishes {best.finish_term}, after "
                f"{settings.end_term}. "
                f"Try a higher unit limit or fewer light terms."
            )
    return best


def _schedule(
    cat, needed, completed, targets, added, settings, ranking
) -> Plan:
    """Place courses term by term under one ranking rule."""
    rank = RANKINGS[ranking]
    plan = Plan(
        "ok", added_prereqs=added, targets=sorted(targets), ranking=ranking
    )
    done, remaining = set(completed), set(needed)
    t, idle = settings.start_term, 0
    year = 3 if settings.skip_summer else 4
    while remaining:
        if not settings.allowed(t):
            t = next_term(t)
            continue
        season, cap, dcap = (
            season_of(t),
            settings.unit_cap(t),
            settings.max_difficulty,
        )
        # re-rank every term: once an "or" group is satisfied by a finished
        # course, its other options stop counting as blockers.
        tail, unlocks = chain_info(cat, remaining, done)
        chosen: list[str] = []
        units = diff = 0
        changed = True
        while changed:  # repeat so co-requisites can join
            changed = False
            for c in sorted(
                remaining - set(chosen),
                key=lambda c: rank(c, cat, tail, unlocks),
            ):
                course = cat[c]
                if season not in course.offered:
                    continue
                if units + course.units > cap or (
                    dcap and diff + course.difficulty > dcap
                ):
                    continue
                if all(
                    _group_ok(g, done, set(chosen)) for g in course.prereqs
                ):
                    chosen.append(c)
                    units += course.units
                    diff += course.difficulty
                    changed = True
        for c in chosen:
            plan.reasons[c] = _reason(
                cat, c, t, tail, unlocks, done, chosen, plan, targets, added
            )
        plan.terms.append(
            {
                "term": t,
                "units": units,
                "unit_cap": cap,
                "difficulty": diff,
                "courses": [
                    {
                        "code": c,
                        "title": cat[c].title,
                        "units": cat[c].units,
                        "difficulty": cat[c].difficulty,
                    }
                    for c in chosen
                ],
            }
        )
        done |= set(chosen)
        remaining -= set(chosen)
        idle = 0 if chosen else idle + 1
        if idle >= year or len(plan.terms) >= MAX_TERMS:
            plan.status = "infeasible"
            plan.issues = _diagnose(cat, remaining, settings, done) or [
                "no course could be placed for a full year"
            ]
            return plan
        t = next_term(t)
    return plan


def _reason(
    cat, c, term, tail, unlocks, done, chosen, plan, targets, added
) -> dict:
    """Record why a course landed in its term, for the explanation."""
    after = []
    for g in cat[c].prereqs:
        for o in g.any_of:
            if o in done or o in chosen:
                after.append(
                    {
                        "code": o,
                        "term": plan.placed.get(
                            o, term if o in chosen else "completed"
                        ),
                    }
                )
                break
    r = {"term": term, "unlocks": unlocks[c], "chain": tail[c], "after": after}
    if set(cat[c].offered) != set(SEASONS):
        r["offered"] = list(cat[c].offered)
    if c in added:
        r["prereq_for"] = added[c]
    if c in targets:
        r["required"] = True
    return r


# ----------------------------------------------------------------------
# WHAT-IF: "WHAT IF I FAIL CS 261?"
# ----------------------------------------------------------------------
def what_if(
    cat: Catalog, targets: set[str], completed: set[str], settings: Settings
) -> dict:
    """Plan normally, then replay with the failed courses retaken.

    Each course in `settings.fail` is failed in the term it was planned
    (or the first term, if already completed). Everything else planned up
    to that term counts as passed.

    Returns:
        both plans and the courses that moved.
    """
    base_settings = replace(settings, fail=())
    base = make_plan(cat, targets, completed, base_settings)
    if base.status == "infeasible":
        return {
            "baseline": base,
            "after": None,
            "moved": [],
            "shift_terms": None,
        }
    placed = base.placed
    fails = list(settings.fail)
    bad = [f for f in fails if f not in placed and f not in completed]
    if bad:
        raise SettingsError(
            f"fail: {bad} are not in your plan or completed courses"
        )

    fail_term = max(
        (placed[f] for f in fails if f in placed),
        key=term_index,
        default=settings.start_term,
    )
    if all(f in completed for f in fails):
        passed = set(completed) - set(fails)
        restart = settings.start_term
        prefix = []
    else:
        cutoff = term_index(fail_term)
        passed = set(completed) | {
            c for c, t in placed.items() if term_index(t) <= cutoff
        }
        passed -= set(fails)
        restart = next_term(fail_term)
        prefix = [t for t in base.terms if term_index(t["term"]) <= cutoff]
    after = make_plan(
        cat,
        targets | set(settings.include),
        passed,
        replace(base_settings, start_term=restart),
    )
    new_placed = {
        **{
            c["code"]: t["term"]
            for t in prefix
            for c in t["courses"]
            if c["code"] not in fails
        },
        **after.placed,
    }
    moved = [
        {"code": c, "from": placed[c], "to": new_placed.get(c)}
        for c in sorted(placed)
        if new_placed.get(c) != placed[c] and c not in completed
    ]
    old_finish = base.finish_term
    new_finish = after.finish_term or (prefix[-1]["term"] if prefix else None)
    shift = None
    if old_finish and new_finish:
        seq = allowed_terms(base_settings, MAX_TERMS * 2)
        shift = (
            seq.index(new_finish) - seq.index(old_finish)
            if new_finish in seq
            else None
        )
    return {
        "baseline": base,
        "after": after,
        "failed_in": fail_term,
        "restart_term": restart,
        "moved": moved,
        "shift_terms": shift,
        "passed": passed,
    }


# ----------------------------------------------------------------------
# INDEPENDENT CHECKER. SHARES NO CODE WITH THE SCHEDULER ON PURPOSE.
# ----------------------------------------------------------------------
def check_plan(
    cat: Catalog,
    terms: list[dict],
    completed: set[str],
    targets: set[str],
    settings: Settings,
) -> list[str]:
    """Return every rule the plan breaks (empty list = valid)."""
    problems = []
    seen_at: dict[str, int] = {}
    last = -1
    for t in terms:
        term = t["term"]
        idx = term_index(term)
        if idx <= last:
            problems.append(f"{term}: terms out of order")
        last = idx
        if idx < term_index(settings.start_term):
            problems.append(f"{term}: before the start term")
        codes = [c["code"] if isinstance(c, dict) else c for c in t["courses"]]
        if codes and settings.skip_summer and term.startswith("summer"):
            problems.append(f"{term}: summer is skipped but has courses")
        units = sum(cat[c].units for c in codes if c in cat)
        cap = (
            settings.light_units
            if term.split("-")[0] in settings.light_terms
            else settings.max_units
        )
        if units > cap:
            problems.append(f"{term}: {units} units over the limit of {cap}")
        if (
            settings.max_difficulty
            and sum(cat[c].difficulty for c in codes if c in cat)
            > settings.max_difficulty
        ):
            problems.append(f"{term}: over the difficulty limit")
        for c in codes:
            if c not in cat:
                problems.append(f"{term}: {c} is not in the catalog")
                continue
            if c in seen_at or c in completed:
                problems.append(f"{term}: {c} is taken twice")
            seen_at[c] = idx
            if term.split("-")[0] not in cat[c].offered:
                problems.append(
                    f"{term}: {c} isn't offered in {term.split('-')[0]}"
                )
            if c in settings.exclude:
                problems.append(f"{term}: {c} was excluded")
    for t in terms:
        idx = term_index(t["term"])
        for c in (
            x["code"] if isinstance(x, dict) else x for x in t["courses"]
        ):
            if c not in cat:
                continue
            for g in cat[c].prereqs:
                ok = False
                for o in g.any_of:
                    if o in completed:
                        ok = True
                    elif o in seen_at and (
                        seen_at[o] < idx
                        or (g.concurrent_ok and seen_at[o] == idx)
                    ):
                        ok = True
                if not ok:
                    problems.append(
                        f"{t['term']}: {c} is missing a prerequisite "
                        f"from {list(g.any_of)}"
                    )
    for c in sorted(targets):
        if c not in completed and c not in seen_at:
            problems.append(f"{c} is required but never planned")
    return problems


def plan_targets(cat: Catalog, program: str | None) -> set[str]:
    """Return the courses a program requires.

    Raises:
        SettingsError: If the program is not in the catalog.
    """
    if not program:
        return set()
    if program not in cat.programs:
        raise SettingsError(f"unknown program {program!r}")
    return set(cat.programs[program]["required"])
