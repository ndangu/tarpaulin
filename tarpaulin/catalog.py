"""Course catalog validation, prerequisites, and term utilities.

- Prerequisites: a list of groups -> every group must hold (AND), and any
  one course in a group satisfies it (OR). concurrent_ok -> the group may
  be met in the same term.
- build_catalog rejects bad codes, duplicates, units outside 1-20, unknown
  seasons or prerequisites, self-prerequisites, loops and programs that
  require unknown courses -> CatalogError at load, never a wrong plan later.
- find_cycle: three-color depth-first search. Every "or" option counts as
  an edge, so a loop through an alternative is still a data error.
- Terms: ids like "fall-26"; term_index orders a year winter, spring,
  summer, fall.
- difficulty: 1-10, defaults to the course level.
- load_default: data/osu_cs_catalog.json, loaded once per process.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field


SEASONS = ("winter", "spring", "summer", "fall")
REGULAR = ("fall", "winter", "spring")
CODE_RE = re.compile(r"^[A-Z]{2,4} \d{3}[A-Z]?$")
TERM_RE = re.compile(r"^(winter|spring|summer|fall)-(\d{2})$")
MAX_UNITS = 20


class CatalogError(ValueError):
    """The catalog data is inconsistent: unknown course, loop, bad field."""


# ----------------------------------------------------------------------
# TERMS
# ----------------------------------------------------------------------
def parse_term(term: str) -> tuple[str, int]:
    """Split a term id into its season and two-digit year.

    Raises:
        ValueError: If it does not look like "fall-26".
    """
    m = TERM_RE.match(term or "")
    if not m:
        raise ValueError(f"term must look like 'fall-26', got {term!r}")
    return m.group(1), int(m.group(2))


def term_index(term: str) -> int:
    """A sortable number: later terms have larger indexes."""
    season, yy = parse_term(term)
    return yy * 4 + SEASONS.index(season)


def term_from_index(i: int) -> str:
    """Convert a term index back to its id, like "fall-26"."""
    return f"{SEASONS[i % 4]}-{i // 4:02d}"


def next_term(term: str) -> str:
    """Return the term after this one."""
    return term_from_index(term_index(term) + 1)


def season_of(term: str) -> str:
    """Return a term's season, like "fall"."""
    return parse_term(term)[0]


# ----------------------------------------------------------------------
# COURSES
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class PrereqGroup:
    """One prerequisite group: any one of its courses satisfies it.

    Attributes:
        any_of: the course codes, any one of which is enough.
        concurrent_ok: True if the course may be taken in the same term.
    """

    any_of: tuple[str, ...]
    concurrent_ok: bool = False


@dataclass(frozen=True)
class Course:
    """One course in the catalog.

    Attributes:
        units: credit units, 1-20.
        prereqs: every group must be satisfied.
        offered: the seasons it runs in.
        difficulty: 1-10, used by the planner's difficulty cap.
    """

    code: str
    title: str
    units: int
    prereqs: tuple[PrereqGroup, ...] = ()
    offered: tuple[str, ...] = SEASONS
    difficulty: int = 1

    @property
    def level(self) -> int:
        """Return the course level from its number: 2 for CS 261."""
        return int(self.code.split()[1][0])


@dataclass
class Catalog:
    """A validated set of courses and the programs that require them."""

    courses: dict[str, Course]
    programs: dict[str, dict] = field(default_factory=dict)
    name: str = ""

    def __contains__(self, code: str) -> bool:
        """Return whether a course code is in the catalog."""
        return code in self.courses

    def __getitem__(self, code: str) -> Course:
        """Return the course with this code."""
        return self.courses[code]

    def dependents(self) -> dict[str, set[str]]:
        """Map each course to the courses that list it as a prerequisite."""
        out = {c: set() for c in self.courses}
        for c in self.courses.values():
            for g in c.prereqs:
                for p in g.any_of:
                    out[p].add(c.code)
        return out

    def public(self) -> list[dict]:
        """Convert the catalog to JSON, sorted by course code."""
        return [
            {
                "code": c.code,
                "title": c.title,
                "units": c.units,
                "prereqs": [
                    {
                        "any_of": list(g.any_of),
                        "concurrent_ok": g.concurrent_ok,
                    }
                    for g in c.prereqs
                ],
                "offered": list(c.offered),
                "difficulty": c.difficulty,
            }
            for c in sorted(self.courses.values(), key=lambda c: c.code)
        ]


def normalize_code(code: str) -> str:
    """'cs261', 'CS-261', ' cs 261 ' -> 'CS 261'."""
    m = re.match(
        r"^\s*([A-Za-z]{2,4})[\s\-_]*(\d{3}[A-Za-z]?)\s*$", code or ""
    )
    return (
        f"{m.group(1).upper()} {m.group(2).upper()}"
        if m
        else (code or "").strip()
    )


def build_catalog(raw: dict) -> Catalog:
    """Validate raw catalog data and return a Catalog. Raises CatalogError."""
    courses: dict[str, Course] = {}
    for row in raw.get("courses", []):
        code = row.get("code", "")
        if not CODE_RE.match(code):
            raise CatalogError(f"bad course code {code!r}")
        if code in courses:
            raise CatalogError(f"duplicate course {code}")
        units = row.get("units")
        if (
            not isinstance(units, int)
            or isinstance(units, bool)
            or not 1 <= units <= MAX_UNITS
        ):
            raise CatalogError(
                f"{code}: units must be an integer 1..{MAX_UNITS}"
            )
        offered = tuple(row.get("offered") or SEASONS)
        bad = [s for s in offered if s not in SEASONS]
        if bad or not offered:
            raise CatalogError(f"{code}: unknown offered terms {bad}")
        groups = []
        for g in row.get("prereqs", []):
            opts = tuple(g.get("any_of") or ())
            if not opts:
                raise CatalogError(f"{code}: empty prerequisite group")
            groups.append(
                PrereqGroup(opts, bool(g.get("concurrent_ok", False)))
            )
        level = int(code.split()[1][0])
        difficulty = row.get("difficulty", max(1, level))
        if not isinstance(difficulty, int) or not 1 <= difficulty <= 10:
            raise CatalogError(f"{code}: difficulty must be an integer 1..10")
        courses[code] = Course(
            code,
            row.get("title", code),
            units,
            tuple(groups),
            offered,
            difficulty,
        )

    for c in courses.values():
        for g in c.prereqs:
            for p in g.any_of:
                if p not in courses:
                    raise CatalogError(
                        f"{c.code}: prerequisite {p} is not in the catalog"
                    )
                if p == c.code:
                    raise CatalogError(
                        f"{c.code} lists itself as a prerequisite"
                    )
    cycle = find_cycle(courses)
    if cycle:
        raise CatalogError("prerequisite loop: " + " -> ".join(cycle))

    programs = raw.get("programs", {})
    for name, prog in programs.items():
        missing = [r for r in prog.get("required", []) if r not in courses]
        if missing:
            raise CatalogError(
                f"program {name}: unknown required courses {missing}"
            )
    return Catalog(courses, programs, raw.get("name", ""))


# depth-first search colors: unvisited, on the stack, finished
_WHITE, _GREY, _BLACK = 0, 1, 2


def find_cycle(courses: dict[str, Course]) -> list[str] | None:
    """Return one prerequisite loop as a path (A -> B -> A), or None.

    Any option in any group counts as an edge: a loop through an
    alternative is still a data error.
    """
    color = {c: _WHITE for c in courses}
    stack: list[str] = []

    def visit(code):
        color[code] = _GREY
        stack.append(code)
        for g in courses[code].prereqs:
            for p in g.any_of:
                if color[p] == _GREY:
                    return stack[stack.index(p) :] + [p]
                if color[p] == _WHITE and (found := visit(p)):
                    return found
        stack.pop()
        color[code] = _BLACK
        return None

    for code in sorted(courses):
        if color[code] == _WHITE and (found := visit(code)):
            return found
    return None


_DEFAULT = None


def load_default() -> Catalog:
    """Return the bundled OSU CS sample catalog, loaded once."""
    global _DEFAULT
    if _DEFAULT is None:
        path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "data",
            "osu_cs_catalog.json",
        )
        with open(path) as f:
            _DEFAULT = build_catalog(json.load(f))
    return _DEFAULT
