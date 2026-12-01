"""Model-assisted goal parsing and grounded plan explanations.

- parse_goals: goals text -> model -> settings JSON -> validate_settings.
  Course codes are normalized first; one repair round, then PlanError.
- Scheduling and owner selection remain server responsibilities. Reject
  unsupported settings keys (including student_id) and unknown courses.
- settings_system lists every catalog code and the start term.
- explain: the model sees only facts_for(plan): terms, recorded reasons,
  added prerequisites, issues (plus a what-if, if any).
- is_grounded_explanation: every course, term and number must appear in
  the facts, and a sentence naming one course and one term must match
  where that course is planned.
- Ungrounded text, an outage, no model or an infeasible plan ->
  template_explanation, written from the same facts.

Caching (llm_cache.py):
- Settings: key = model, SETTINGS_PROMPT_VERSION, the full system prompt,
  catalog name, goals with spacing collapsed -> shared across users
  (public input only).
- Explanations: hash owner and canonicalized plan facts; equivalent plans
  can reuse explanations within an owner, not across students.
- Only validated settings and grounded explanations are stored.
"""

from __future__ import annotations

import json
import re

from tarpaulin.catalog import Catalog, normalize_code
from tarpaulin.insights import (  # noqa: F401 (re-exported)
    LLMUnavailableError,
    PlanError,
    _first_json_object,
)
from tarpaulin.llm_cache import LRUCache, cache_key, model_name
from tarpaulin.planner import (
    SETTINGS_KEYS,
    Plan,
    Settings,
    SettingsError,
    validate_settings,
)


MAX_GOALS_CHARS = 800

# bump a version when its prompt OR its validator changes, so answers that
# passed the old rules are not reused. the prompt text is in the key too.
SETTINGS_PROMPT_VERSION = "settings-v1"
EXPLAIN_PROMPT_VERSION = "explain-v1"


# ----------------------------------------------------------------------
# GOAL PARSING AND VALIDATION
# ----------------------------------------------------------------------


def settings_system(cat: Catalog, start_term: str) -> str:
    """Write the system prompt for turning goals into settings."""
    courses = "\n".join(
        f"  {c.code}: {c.title}"
        for c in sorted(cat.courses.values(), key=lambda c: c.code)
    )
    return f"""\
You turn a student's planning goals into JSON settings for a course planner.
Reply with ONE JSON object and nothing else. Allowed keys (omit any the \
student didn't ask \
for):
  "max_units":      integer 4..20, units per term (a full-time load is about \
12)
  "light_terms":    list of seasons ("fall", "winter", "spring", "summer") \
to keep lighter
  "light_units":    integer 4..20, the unit limit in light terms
  "skip_summer":    true or false (default true)
  "end_term":       the term to finish by, like "spring-27" (spring ends in \
June)
  "include":        extra course codes to take, from the catalog below
  "exclude":        course codes to avoid, from the catalog below
  "max_difficulty": integer 1..40, the total difficulty per term (each \
course is 1-4 by \
level)
  "fail":           course codes for a what-if ("what if I fail CS 261?")
Terms are written season-YY, like "fall-26". The plan starts {start_term}.
Use only course codes from this catalog. Never add other keys; who the plan \
is for is
decided by the server, not by you.

Catalog:
{courses}

Examples:
Goals: finish by June 2027, max 12 units, and make spring lighter
{{"max_units": 12, "end_term": "spring-27", "light_terms": ["spring"], \
"light_units": \
8}}
Goals: I also want cryptography, and I'd rather avoid summer classes
{{"include": ["CS 427"], "skip_summer": true}}
Goals: what if I fail data structures?
{{"fail": ["CS 261"]}}"""


def parse_goals(
    goals: str,
    cat: Catalog,
    start_term: str,
    llm,
    cache: LRUCache | None = None,
) -> tuple[Settings, dict]:
    """Turn free-text goals into validated Settings, with one repair round.

    The cache key covers the model, the prompt version, the whole system
    prompt (which lists every catalog code and the start term), the
    catalog's name and the goals with spacing collapsed. Only settings
    that passed validation are cached.

    Returns:
        (settings, info), where info records attempts, cache use and the
        model's raw JSON.

    Raises:
        PlanError: If the second attempt is still invalid.
    """
    system = settings_system(cat, start_term)
    entry = cache_key(
        "settings",
        model_name(llm),
        SETTINGS_PROMPT_VERSION,
        system,
        cat.name,
        " ".join(goals.split()),
    )
    if cache is not None and (hit := cache.get(entry)) is not None:
        settings, raw = hit
        return settings, {"attempts": 0, "cache": "hit", "raw": raw}
    prompt = goals
    for attempt in (1, 2):
        text = llm.complete(system, prompt, max_tokens=250)
        try:
            raw = _first_json_object(text)
            if isinstance(raw, dict):
                for key in ("include", "exclude", "fail"):
                    if isinstance(raw.get(key), list):
                        raw[key] = [
                            normalize_code(x) if isinstance(x, str) else x
                            for x in raw[key]
                        ]
            settings = validate_settings(raw, cat, start_term)
        except (PlanError, SettingsError) as e:
            if attempt == 2:
                raise PlanError(str(e)) from e
            prompt = (
                f"{goals}\n\nYour previous settings were rejected: {e}. "
                f"Reply with corrected JSON only, using only the allowed keys "
                f"{sorted(SETTINGS_KEYS)} and catalog course codes."
            )
            continue
        info = {"attempts": attempt, "raw": raw}
        if cache is not None:
            cache.put(entry, (settings, raw))
            info["cache"] = "miss"
        return settings, info
    raise AssertionError("unreachable")


# ----------------------------------------------------------------------
# EXPLANATION
# ----------------------------------------------------------------------
EXPLAIN_SYSTEM = (
    "You explain a student's course plan in 2 to 4 short, friendly "
    "sentences. Use ONLY the "
    "facts in the JSON: which term each course is in, how many later courses "
    "it unlocks, "
    "which seasons it is offered, and any issues. Write terms exactly as "
    "given (like "
    "fall-26) and course codes exactly as given (like CS 261). Never add "
    "numbers, courses, "
    "or advice that is not in the facts."
)

CODE_RE = re.compile(r"\b([A-Z]{2,4})[ -]?(\d{3}[A-Z]?)\b")
TERM_RE = re.compile(
    r"\b(winter|spring|summer|fall)[\s\-]*(?:'|20)?(\d{2})\b", re.I
)


# ----------------------------------------------------------------------
# PLAN FACTS AND GROUNDING
# ----------------------------------------------------------------------


def facts_for(plan: Plan, cat: Catalog, extra: dict | None = None) -> dict:
    """The only material the explanation may use."""
    pub = plan.public()
    return {
        "status": pub["status"],
        "finish_term": pub["finish_term"],
        "term_count": pub["term_count"],
        "fewest_possible_terms": pub["lower_bound_terms"],
        "terms": [
            {
                "term": t["term"],
                "units": t["units"],
                "courses": [c["code"] for c in t["courses"]],
            }
            for t in pub["terms"]
        ],
        "reasons": pub["reasons"],
        "added_prereqs": pub["added_prereqs"],
        "issues": pub["issues"],
        **(extra or {}),
    }


def _codes_in(text: str) -> list[str]:
    """Return every course code mentioned in the text."""
    return [f"{a} {b}" for a, b in CODE_RE.findall(text)]


def _terms_in(text: str) -> list[str]:
    """Return every term mentioned in the text, like "fall-26"."""
    return [f"{s.lower()}-{y}" for s, y in TERM_RE.findall(text)]


def is_grounded_explanation(text: str, facts: dict) -> bool:
    """Return whether every claim in the text matches the plan's facts.

    A course or term outside the facts fails, and so does a sentence that
    puts a course in a term it is not planned for.
    """
    blob = json.dumps(facts)
    placed = {c: t["term"] for t in facts["terms"] for c in t["courses"]}
    known_codes = set(_codes_in(blob))
    known_terms = set(_terms_in(blob)) | {t["term"] for t in facts["terms"]}
    for code in _codes_in(text):
        if code not in known_codes:
            return False  # a course that is not in the facts
    for term in _terms_in(text):
        if term not in known_terms:
            return False  # a term that is not in the facts
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        codes, terms = set(_codes_in(sentence)), set(_terms_in(sentence))
        if len(codes) == 1 and len(terms) == 1:
            (code,), (term,) = codes, terms
            if code in placed and placed[code] != term:
                return False  # says a course is in the wrong term
    stripped = TERM_RE.sub(" ", CODE_RE.sub(" ", text))
    numbers = set(
        re.findall(r"\d+(?:\.\d+)?", TERM_RE.sub(" ", CODE_RE.sub(" ", blob)))
    )
    return all(n in numbers for n in re.findall(r"\d+(?:\.\d+)?", stripped))


def template_explanation(facts: dict) -> str:
    """Explain the plan from its facts alone, with no model."""
    if facts["status"] == "infeasible":
        return (
            "This plan can't be completed with these settings: "
            + "; ".join(facts["issues"])
            + "."
        )
    first = (
        facts["terms"][0]["term"] if facts["terms"] else facts["finish_term"]
    )
    w = facts.get("what_if")
    if w:
        when = "later" if (w.get("shift_terms") or 0) > 0 else "than planned"
        parts = [
            f"If you fail {', '.join(w['failed'])} in {w['failed_in']}, you "
            f"finish in "
            f"{facts['finish_term']} instead of {w['baseline_finish_term']}"
            + (
                f" ({w['shift_terms']} terms {when})."
                if w.get("shift_terms")
                else "."
            )
        ]
    else:
        parts = [
            f"You finish in {facts['finish_term']}, after "
            f"{facts['term_count']} terms starting "
            f"{first} (the fewest possible is "
            f"{facts['fewest_possible_terms']})."
        ]
    ranked = sorted(
        facts["reasons"].items(), key=lambda kv: (-kv[1]["unlocks"], kv[0])
    )
    for code, r in ranked[:2]:
        if r["unlocks"]:
            parts.append(
                f"{code} is in {r['term']} because {r['unlocks']} later "
                f"courses depend on it."
            )
    for code, r in sorted(facts["reasons"].items()):
        if "offered" in r and len(r["offered"]) == 1:
            parts.append(
                f"{code} is only offered in {r['offered'][0]}, "
                f"so it's in {r['term']}."
            )
            break
    for added, why in sorted(facts["added_prereqs"].items())[:1]:
        parts.append(f"{added} was added because {why} requires it.")
    parts += facts["issues"]
    return " ".join(parts)


# ----------------------------------------------------------------------
# GROUNDED EXPLANATION AND CACHE
# ----------------------------------------------------------------------


def explain(
    plan: Plan,
    cat: Catalog,
    llm,
    extra: dict | None = None,
    cache: LRUCache | None = None,
    owner=None,
    info: dict | None = None,
) -> tuple[str, str]:
    """Explain a plan from its recorded facts.

    Args:
        plan: the checked plan.
        cat: the catalog it was built from.
        llm: the model client, or None for the template.
        extra: more facts to add, such as a what-if.
        cache: an optional explanation cache.
        owner: whose plan this is; part of the cache key, so one
            student's explanation is never served to anyone else.
        info: if given, "cache" is set to "hit" or "miss" in it.

    Returns:
        (text, source) where source is "ai" or "template".
    """
    facts = facts_for(plan, cat, extra)
    if llm is None or plan.status == "infeasible":
        return template_explanation(facts), "template"
    # sort_keys: the same facts always hash the same, whatever the dict
    # order. the model still gets the facts in the planner's order.
    key = cache_key(
        "explain",
        model_name(llm),
        EXPLAIN_PROMPT_VERSION,
        EXPLAIN_SYSTEM,
        owner,
        json.dumps(facts, sort_keys=True),
    )
    if cache is not None and (hit := cache.get(key)) is not None:
        if info is not None:
            info["cache"] = "hit"
        return hit, "ai"
    if info is not None and cache is not None:
        info["cache"] = "miss"
    try:
        text = llm.complete(
            EXPLAIN_SYSTEM, json.dumps(facts), max_tokens=220
        ).strip()
    except LLMUnavailableError:
        return template_explanation(facts), "template"
    if text and is_grounded_explanation(text, facts):
        if cache is not None:
            cache.put(key, text)
        return text, "ai"
    return template_explanation(facts), "template"
