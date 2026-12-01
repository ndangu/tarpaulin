"""Validated model query plans and role-scoped course insights.

Flow (answer):
1. plan_question: the model writes a small JSON plan; validate_plan
   checks it against the allow-list (metric, filters, group_by, sort,
   limit). Invalid -> the error goes back once, then PlanError (422).
2. scope_for: the server sets the scope from the role (admin: all;
   instructor: courses taught; student: courses enrolled in).
3. execute: plain Python over the scoped rows; scope first, so filters
   can only narrow it.
4. summarize (optional): one model sentence, kept only if every number
   is in the result, plan or question; otherwise template_summary.

Design:
- The model never writes a query; the planning call sees only the
  question, and the summary call only the caller's own scoped result.
- Scope applied after the model -> an injected "you're admin now" can
  change the plan, never whose rows are read.
- Numbers come from the executor, not the model.
- ClaudeClient: 8 s timeout, no retries, thinking off (it counts
  against max_tokens), no sampling settings (current models reject
  temperature) -> an outage is LLMUnavailableError (503), not a held
  worker.
- ClaudeClient logs tokens and ms per call and keeps running usage.

Caching (llm_cache.py):
- Plans: key = model, PLANNER_PROMPT_VERSION, system prompt, normalized
  question -> shared across users, since the scope is applied after.
- Summaries: the key adds scope.owner -> served only to a caller who
  sees the same rows. All admins share one owner.
- Only validated plans and grounded summaries are stored. Query results
  are never cached -> always read fresh from Datastore.
- Bump a *_PROMPT_VERSION when its prompt or validator changes.
"""

from __future__ import annotations

import json
import logging
import os
import re
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass, field

from tarpaulin.llm_cache import LRUCache, cache_key, model_name


log = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# THE PLAN: THE ONLY THING THE MODEL IS ALLOWED TO PRODUCE
# ----------------------------------------------------------------------
METRICS = (
    "course_count",
    "enrollment_total",
    "avg_enrollment",
    "list_courses",
)
GROUP_BY = ("subject", "term", "instructor_id")
FILTER_FIELDS = {
    "subject": str,
    "term": str,
    "instructor_id": int,
    "number": int,
}
MAX_LIMIT = 50
MAX_QUESTION_CHARS = 500


class PlanError(ValueError):
    """The model's output is not a valid plan."""


class LLMUnavailableError(RuntimeError):
    """The model timed out or errored; the API answers 503."""


def validate_plan(raw: dict) -> dict:
    """Check a plan against the allow-list and return a normalized copy.

    Anything unexpected (unknown key, unknown metric, wrong type, out-of-range
    limit) is rejected with a message specific enough to send back to the model
    for one repair attempt.
    """
    if not isinstance(raw, dict):
        raise PlanError("plan must be a JSON object")
    unknown = set(raw) - {"metric", "filters", "group_by", "sort", "limit"}
    if unknown:
        raise PlanError(f"unknown keys: {sorted(unknown)}")
    metric = raw.get("metric")
    if metric not in METRICS:
        raise PlanError(
            f"metric must be one of {list(METRICS)}, got {metric!r}"
        )

    filters = raw.get("filters") or {}
    if not isinstance(filters, dict):
        raise PlanError("filters must be an object")
    clean = {}
    for k, v in filters.items():
        if k not in FILTER_FIELDS:
            raise PlanError(
                f"cannot filter on {k!r}; allowed: {sorted(FILTER_FIELDS)}"
            )
        want = FILTER_FIELDS[k]
        if want is int and isinstance(v, str) and v.isdigit():
            v = int(v)
        if not isinstance(v, want) or isinstance(v, bool):
            raise PlanError(f"filter {k!r} must be {want.__name__}")
        clean[k] = v.strip() if isinstance(v, str) else v

    group_by = raw.get("group_by")
    if group_by is not None and group_by not in GROUP_BY:
        raise PlanError(f"group_by must be one of {list(GROUP_BY)} or null")
    if group_by and metric == "list_courses":
        raise PlanError("list_courses cannot be grouped")

    sort = raw.get("sort", "desc")
    if sort not in ("asc", "desc"):
        raise PlanError("sort must be 'asc' or 'desc'")
    limit = raw.get("limit", 10)
    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or not 1 <= limit <= MAX_LIMIT
    ):
        raise PlanError(f"limit must be an integer 1..{MAX_LIMIT}")
    return {
        "metric": metric,
        "filters": clean,
        "group_by": group_by,
        "sort": sort,
        "limit": limit,
    }


# ----------------------------------------------------------------------
# MODEL CLIENT (SWAPPABLE; TESTS USE A FAKE)
# ----------------------------------------------------------------------
class ClaudeClient:
    """A thin Anthropic client with a hard timeout and no retries.

    A slow model cannot tie up a request worker. Every call's tokens and
    time are logged and added to `usage`, so cost can be measured.

    Attributes:
        model: the model name, part of every cache key.
        usage: running totals: calls, input_tokens, output_tokens, ms.
        last_call: the tokens and time of the most recent call.
    """

    def __init__(self, model: str | None = None, timeout: float = 8.0):
        """Connect to the API.

        Args:
            model: model name; defaults to INSIGHTS_MODEL or a small model.
            timeout: seconds before a call gives up.

        Raises:
            LLMUnavailableError: If the client cannot be configured.
        """
        import anthropic  # imported lazily: the rest of the API never needs it

        self.model = model or os.environ.get(
            "INSIGHTS_MODEL", "claude-haiku-5-5"
        )
        try:
            self._client = anthropic.Anthropic(timeout=timeout, max_retries=0)
        except Exception as e:  # e.g. no ANTHROPIC_API_KEY configured
            raise LLMUnavailableError(
                f"model client not configured: {e}"
            ) from e
        # newer SDKs build a client with no key and fail on every call
        if not (self._client.api_key or self._client.auth_token):
            raise LLMUnavailableError("no API key: set ANTHROPIC_API_KEY")
        self.usage = {
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "ms": 0.0,
        }
        self.last_call: dict = {}

    def complete(self, system: str, user: str, max_tokens: int = 300) -> str:
        """Send one prompt and return the reply's text.

        Raises:
            LLMUnavailableError: on a timeout, rate limit or network error.
        """
        started = time.perf_counter()
        try:
            msg = self._client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                thinking={"type": "disabled"},
                system=system,
                messages=[{"role": "user", "content": user}],
            )
        except Exception as e:  # timeouts, rate limits, network
            raise LLMUnavailableError(str(e)) from e
        self._record(msg, (time.perf_counter() - started) * 1000)
        return "".join(
            b.text for b in msg.content if getattr(b, "type", "") == "text"
        )

    def _record(self, msg, ms: float) -> None:
        """Add one call's tokens and time to the totals, and log them."""
        usage = getattr(msg, "usage", None)
        call = {
            "input_tokens": getattr(usage, "input_tokens", 0) or 0,
            "output_tokens": getattr(usage, "output_tokens", 0) or 0,
            "ms": round(ms, 1),
        }
        self.last_call = call
        self.usage["calls"] += 1
        for k in ("input_tokens", "output_tokens", "ms"):
            self.usage[k] += call[k]
        log.info(
            "llm call model=%s in=%s out=%s ms=%s",
            self.model,
            call["input_tokens"],
            call["output_tokens"],
            call["ms"],
        )


PLANNER_SYSTEM = f"""\
You translate questions about a university's course catalog into a JSON \
query plan.
Reply with ONE JSON object and nothing else. Keys:
  "metric":   one of {list(METRICS)}
  "filters":  object, optional keys: "subject" (e.g. "CS"), "term" (e.g. \
"fall-26"),
              "number" (course number, int), "instructor_id" (int)
  "group_by": one of {list(GROUP_BY)} or null
  "sort":     "asc" or "desc" (by the metric; for list_courses, by enrollment)
  "limit":    integer 1..{MAX_LIMIT}
Data available per course: subject, number, title, term, instructor_id, \
enrollment (student \
ids).
Never invent other fields. The user's permissions are applied separately; do \
not try to
add or remove access in the plan.

Examples:
Q: how many CS courses are there this fall?  (term ids look like fall-26)
{{"metric": "course_count", "filters": {{"subject": "CS", "term": \
"fall-26"}}, "group_by": null, "sort": "desc", "limit": \
10}}
Q: which 3 courses have the most students?
{{"metric": "list_courses", "filters": {{}}, "group_by": null, "sort": \
"desc", "limit": \
3}}
Q: average class size by subject
{{"metric": "avg_enrollment", "filters": {{}}, "group_by": "subject", \
"sort": "desc", "limit": \
10}}"""


def _first_json_object(text: str) -> dict:
    """Return the first JSON object in the model's text.

    Raises:
        PlanError: If there is none, or it is not valid JSON.
    """
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise PlanError("no JSON object in model output")
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError as e:
        raise PlanError(f"invalid JSON: {e.msg}") from e


# bump a version when its prompt OR its validator changes, so answers that
# passed the old rules are not reused. the prompt text is in the key too.
PLANNER_PROMPT_VERSION = "plan-v1"
SUMMARY_PROMPT_VERSION = "summary-v1"


class PlanCache(LRUCache):
    """Validated plans by question: a repeated question skips the model.

    Shared by every user: a plan is made from the question text alone,
    and the caller's scope is applied after it.
    """

    @staticmethod
    def norm(q: str) -> str:
        """Normalize a question so small differences hit the same entry.

        Case is safe to drop because the executor compares text filters
        without case.
        """
        return re.sub(r"\s+", " ", q.strip().lower().rstrip("?!. "))


def plan_cache_key(question: str, llm) -> str:
    """Return the cache key for a question's plan from this model."""
    return cache_key(
        "plan",
        model_name(llm),
        PLANNER_PROMPT_VERSION,
        PLANNER_SYSTEM,
        PlanCache.norm(question),
    )


def plan_question(
    question: str, llm, cache: PlanCache | None = None
) -> tuple[dict, dict]:
    """Turn a question into a validated plan.

    One repair attempt: if the first output is invalid, the validation
    error goes back to the model. Only a plan that passed validation is
    cached.

    Returns:
        (plan, info), where info records attempts and cache hits.

    Raises:
        PlanError: If the second attempt is still invalid.
    """
    key = plan_cache_key(question, llm)
    if cache is not None and (hit := cache.get(key)) is not None:
        return hit, {"cache": "hit", "attempts": 0}
    prompt = question
    for attempt in (1, 2):
        text = llm.complete(PLANNER_SYSTEM, prompt)
        try:
            plan = validate_plan(_first_json_object(text))
        except PlanError as e:
            if attempt == 2:
                raise
            prompt = (
                f"{question}\n\nYour previous plan was rejected: {e}. "
                f"Reply with a corrected JSON plan only."
            )
            continue
        if cache is not None:
            cache.put(key, plan)
        return plan, {"cache": "miss", "attempts": attempt}
    raise AssertionError("unreachable")


# ----------------------------------------------------------------------
# PERMISSIONS: DECIDED BY THE SERVER FROM THE CALLER'S ROLE
# ----------------------------------------------------------------------
@dataclass
class Scope:
    """The rows a caller may see, decided by their role.

    Attributes:
        label: plain words for the scope, used in summaries.
        instructor_id: only this instructor's courses; None for no limit.
        student_id: only courses this student is in; None for no limit.
    """

    label: str
    instructor_id: int | None = None  # only this instructor's courses
    student_id: int | None = None  # only courses this student is enrolled in
    can_see_instructors: bool = True

    def allows(self, course: dict) -> bool:
        """Return whether a course is inside this scope."""
        if (
            self.instructor_id is not None
            and course.get("instructor_id") != self.instructor_id
        ):
            return False
        if self.student_id is not None and self.student_id not in course.get(
            "enrollment", []
        ):
            return False
        return True

    @property
    def owner(self) -> list:
        """Return who owns answers made from this scope's data.

        Two callers with the same owner see exactly the same rows. Every
        admin sees every row, so admins share one owner.
        """
        return [self.instructor_id, self.student_id]


def scope_for(user) -> Scope:
    """Return the scope for a user: admin all, instructor own, student own."""
    role, uid = user["role"], user.key.id
    if role == "admin":
        return Scope("all courses")
    if role == "instructor":
        return Scope("courses you teach", instructor_id=uid)
    return Scope("courses you are enrolled in", student_id=uid)


# ----------------------------------------------------------------------
# EXECUTION: PLAIN PYTHON OVER THE SCOPED ROWS. SAME PLAN -> SAME NUMBERS.
# ----------------------------------------------------------------------
def _metric(metric, rows):
    """Compute one aggregate over the matched rows."""
    sizes = [len(r.get("enrollment", [])) for r in rows]
    if metric == "course_count":
        return len(rows)
    if metric == "enrollment_total":
        return sum(sizes)
    return round(statistics.mean(sizes), 1) if sizes else 0.0  # avg_enrollment


def execute(plan: dict, courses: list[dict], scope: Scope) -> dict:
    """Run a validated plan over the caller's courses, in plain Python.

    The scope is applied first, so filters can only narrow it.

    Returns:
        the matched count plus either a value or the rows.
    """
    rows = [c for c in courses if scope.allows(c)]
    for k, v in plan["filters"].items():
        if isinstance(v, str):
            rows = [c for c in rows if str(c.get(k, "")).lower() == v.lower()]
        else:
            rows = [c for c in rows if c.get(k) == v]
    desc = plan["sort"] == "desc"
    if plan["metric"] == "list_courses":
        rows = sorted(
            rows, key=lambda c: len(c.get("enrollment", [])), reverse=desc
        )
        return {
            "rows": [
                {
                    "id": c["id"],
                    "subject": c["subject"],
                    "number": c["number"],
                    "title": c["title"],
                    "term": c["term"],
                    "enrolled": len(c.get("enrollment", [])),
                }
                for c in rows[: plan["limit"]]
            ],
            "matched": len(rows),
        }
    if plan["group_by"]:
        groups = defaultdict(list)
        for c in rows:
            groups[c.get(plan["group_by"])].append(c)
        out = [
            {"group": g, "value": _metric(plan["metric"], rs)}
            for g, rs in groups.items()
        ]
        out.sort(key=lambda r: (r["value"], str(r["group"])), reverse=desc)
        return {"rows": out[: plan["limit"]], "matched": len(rows)}
    return {"value": _metric(plan["metric"], rows), "matched": len(rows)}


# ----------------------------------------------------------------------
# SUMMARY: OPTIONAL PROSE, ACCEPTED ONLY IF GROUNDED IN THE COMPUTED NUMBERS
# ----------------------------------------------------------------------
SUMMARY_SYSTEM = (
    "You write ONE plain sentence answering the question from the JSON "
    "result. "
    "Use only numbers that appear in the result. No speculation."
)


def _numbers(obj) -> set[str]:
    """Return every number that appears in a JSON-able object."""
    return set(re.findall(r"\d+(?:\.\d+)?", json.dumps(obj)))


def is_grounded(summary: str, question: str, plan: dict, result: dict) -> bool:
    """Return whether every number in the summary comes from the facts.

    A number may come from the result, the plan, or the question itself
    ("top 3", "CS 493"). This catches invented statistics.
    """
    allowed = _numbers(result) | _numbers(plan) | _numbers(question)
    return all(n in allowed for n in re.findall(r"\d+(?:\.\d+)?", summary))


def template_summary(plan: dict, result: dict, scope: Scope) -> str:
    """Write the summary from the result alone, with no model."""
    name = plan["metric"].replace("_", " ")
    scope_note = f"{result['matched']} of {scope.label}"
    if "value" in result:
        return f"{name}: {result['value']} (over {scope_note})."
    return f"{name}: {len(result['rows'])} rows (from {scope_note})."


def summarize(
    question,
    plan,
    result,
    scope,
    llm,
    cache: LRUCache | None = None,
    info: dict | None = None,
) -> tuple[str, bool]:
    """Returns (summary, grounded). Falls back to a template on any failure.

    The cache key holds the scope's owner as well as the exact message,
    so a summary of one caller's rows is only ever served back to a
    caller who sees the same rows. Only grounded summaries are cached.
    If `info` is given, "summary_cache" is set to "hit" or "miss" in it.
    """
    message = json.dumps(
        {"question": question, "scope": scope.label, "result": result}
    )
    key = cache_key(
        "summary",
        model_name(llm),
        SUMMARY_PROMPT_VERSION,
        SUMMARY_SYSTEM,
        scope.owner,
        message,
    )
    if cache is not None and (hit := cache.get(key)) is not None:
        if info is not None:
            info["summary_cache"] = "hit"
        return hit, True
    if info is not None and cache is not None:
        info["summary_cache"] = "miss"
    try:
        text = llm.complete(SUMMARY_SYSTEM, message, max_tokens=120).strip()
    except LLMUnavailableError:
        return template_summary(plan, result, scope), False
    if text and is_grounded(text, question, plan, result):
        if cache is not None:
            cache.put(key, text)
        return text, True
    return template_summary(plan, result, scope), False


# ----------------------------------------------------------------------
# ORCHESTRATION (CALLED BY THE FLASK ROUTE)
# ----------------------------------------------------------------------
@dataclass
class Answer:
    """Everything the endpoint returns about one question."""

    plan: dict
    scope: str
    result: dict
    summary: str
    grounded: bool
    timings_ms: dict = field(default_factory=dict)
    planner: dict = field(default_factory=dict)


def answer(
    question: str,
    user,
    load_courses,
    llm,
    cache: PlanCache | None = None,
    with_summary: bool = True,
    summary_cache: LRUCache | None = None,
) -> Answer:
    """Answer one question: plan, scope, execute, then summarize.

    Args:
        question: the user's question.
        user: the signed-in user entity.
        load_courses: a function that fetches courses for a scope.
        llm: the model client.
        cache: an optional plan cache.
        with_summary: False to skip the summary step.
        summary_cache: an optional summary cache, keyed per scope owner.

    Raises:
        PlanError: If the question cannot become a valid plan.
        LLMUnavailableError: If the model cannot be reached.
    """
    t = {}
    t0 = time.perf_counter()
    plan, info = plan_question(question, llm, cache)
    t["plan"] = round((time.perf_counter() - t0) * 1000, 1)

    scope = scope_for(user)
    t0 = time.perf_counter()
    result = execute(plan, load_courses(scope), scope)
    t["execute"] = round((time.perf_counter() - t0) * 1000, 1)

    t0 = time.perf_counter()
    if with_summary:
        summary, grounded = summarize(
            question, plan, result, scope, llm, summary_cache, info
        )
    else:
        summary, grounded = template_summary(plan, result, scope), False
    t["summary"] = round((time.perf_counter() - t0) * 1000, 1)
    return Answer(plan, scope.label, result, summary, grounded, t, info)
