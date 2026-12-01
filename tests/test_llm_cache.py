"""Model cache eviction, invalidation, and authorization isolation tests.

- A counting fake model -> exact calls per step, offline.
- Two students with identical results never share a summary; an
  explanation is never served to another owner.
- Rejected plans, invalid settings and ungrounded text are not stored; a
  new model or prompt version misses.
- ClaudeClient records tokens and time per call.
"""

import json
from collections import Counter
from types import SimpleNamespace

import pytest

import main
from tarpaulin import catalog, insights, llm_cache, planner, planner_ai
from tests.conftest import make_user, token
from tests.fake_datastore import Entity


CAT = catalog.load_default()
COUNT = {
    "metric": "course_count",
    "filters": {},
    "group_by": None,
    "sort": "desc",
    "limit": 10,
}


class CountingLLM:
    """Answers every AI step and counts the calls per step.

    plan, settings: what the planner and settings steps return.
    summary: a fixed summary, or None to echo the matched count.
    explanation: a fixed explanation, or None for the template text.
    """

    def __init__(
        self,
        model="fake-a",
        plan=COUNT,
        settings=None,
        summary=None,
        explanation=None,
    ):
        self.model = model
        self.plan, self.settings = plan, settings or {}
        self.summary, self.explanation = summary, explanation
        self.calls = Counter()

    def complete(self, system, user, max_tokens=300):
        if system == insights.PLANNER_SYSTEM:
            self.calls["plan"] += 1
            p = self.plan
            return p if isinstance(p, str) else json.dumps(p)
        if system == insights.SUMMARY_SYSTEM:
            self.calls["summary"] += 1
            if self.summary is not None:
                return self.summary
            return f"That matched {json.loads(user)['result']['matched']}."
        if system == planner_ai.EXPLAIN_SYSTEM:
            self.calls["explain"] += 1
            if self.explanation is not None:
                return self.explanation
            return planner_ai.template_explanation(json.loads(user))
        self.calls["settings"] += 1
        s = self.settings
        return s if isinstance(s, str) else json.dumps(s)


@pytest.fixture
def world(db):
    """1 admin, 1 instructor, 2 students who are each in 3 courses."""
    admin = make_user(db, "admin", "admin")
    i1 = make_user(db, "i1", "instructor")
    s1, s2 = make_user(db, "s1", "student"), make_user(db, "s2", "student")
    for number, students in (
        (493, [s1, s2]),
        (361, [s1]),
        (231, [s2]),
        (325, [s1, s2]),
    ):
        c = Entity(key=db.key(main.COURSES))
        c.update(
            {
                "subject": "CS",
                "number": number,
                "title": f"CS {number}",
                "term": "fall-26",
                "instructor_id": i1.key.id,
                "enrollment": [s.key.id for s in students],
            }
        )
        db.put(c)
    return dict(admin=admin, i1=i1, s1=s1, s2=s2)


@pytest.fixture
def use_llm(monkeypatch):
    def install(llm):
        monkeypatch.setattr(main, "insights_llm", lambda: llm)
        return llm

    return install


def ask(client, sub, q, **extra):
    return client.post(
        "/insights/ask", json={"question": q, **extra}, headers=token(sub)
    ).get_json()


def plan_for(client, sub, body, path="/planner/plan"):
    return client.post(
        path, json={"start_term": "fall-26", **body}, headers=token(sub)
    ).get_json()


# ----------------------------------------------------------------------
# THE CACHE ITSELF
# ----------------------------------------------------------------------


def test_lru_evicts_the_least_recently_used_entry():
    cache = llm_cache.LRUCache(size=2)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.get("a")  # "a" is now the most recent
    cache.put("c", 3)
    assert cache.get("b") is None and cache.get("a") == 1 and len(cache) == 2


def test_editing_a_returned_value_does_not_change_the_cache():
    cache = llm_cache.LRUCache()
    cache.put("k", {"filters": {}})
    cache.get("k")["filters"]["instructor_id"] = 7
    assert cache.get("k") == {"filters": {}}


def test_stats_count_hits_and_misses():
    cache = llm_cache.LRUCache()
    cache.get("k")
    cache.put("k", "v")
    cache.get("k")
    assert cache.stats() == {
        "hits": 1,
        "misses": 1,
        "hit_rate": 0.5,
        "entries": 1,
    }


def test_key_changes_with_model_or_prompt_version():
    base = llm_cache.cache_key("plan", "model-a", "v1", "question")
    assert base == llm_cache.cache_key("plan", "model-a", "v1", "question")
    assert base != llm_cache.cache_key("plan", "model-b", "v1", "question")
    assert base != llm_cache.cache_key("plan", "model-a", "v2", "question")


# ----------------------------------------------------------------------
# INSIGHTS: PLANS ARE SHARED, SUMMARIES ARE PER OWNER
# ----------------------------------------------------------------------


def test_plan_cache_misses_for_a_different_model():
    cache = insights.PlanCache()
    a, b = CountingLLM("model-a"), CountingLLM("model-b")
    insights.plan_question("How many courses?", a, cache)
    insights.plan_question("How many courses?", b, cache)
    insights.plan_question("how many courses", a, cache)
    assert a.calls["plan"] == 1 and b.calls["plan"] == 1


def test_a_rejected_plan_is_not_cached():
    cache = insights.PlanCache()
    with pytest.raises(insights.PlanError):
        insights.plan_question("hi", CountingLLM(plan="no json"), cache)
    llm = CountingLLM()
    _, info = insights.plan_question("hi", llm, cache)
    assert info["cache"] == "miss" and llm.calls["plan"] == 1


def test_a_shared_plan_still_reads_only_the_callers_rows(
    client, world, use_llm
):
    llm = use_llm(CountingLLM())
    admin = ask(client, "admin", "how many courses?", summary=False)
    student = ask(client, "s1", "how many courses?", summary=False)
    assert llm.calls["plan"] == 1 and student["planner"]["cache"] == "hit"
    assert admin["result"]["value"] == 4 and student["result"]["value"] == 3


def test_same_owner_asking_again_reuses_the_summary(client, world, use_llm):
    llm = use_llm(CountingLLM())
    first = ask(client, "i1", "how many courses do I teach?")
    again = ask(client, "i1", "how many courses do I teach?")
    assert llm.calls["summary"] == 1
    assert first["planner"]["summary_cache"] == "miss"
    assert again["planner"]["summary_cache"] == "hit"
    assert again["summary"] == first["summary"] and again["grounded"]


def test_identical_results_for_two_students_never_share_a_summary(
    client, world, use_llm
):
    # both students are in 3 courses, so the model's whole input (question,
    # scope label, result) is the same. only the owner in the key keeps
    # one student's cached answer from reaching the other.
    llm = use_llm(CountingLLM())
    s1 = ask(client, "s1", "how many courses am I in?")
    s2 = ask(client, "s2", "how many courses am I in?")
    assert s1["result"] == s2["result"]
    assert llm.calls["summary"] == 2
    assert s2["planner"]["summary_cache"] == "miss"


def test_an_ungrounded_summary_is_not_cached(client, world, use_llm):
    llm = use_llm(CountingLLM(summary="You have 99 courses."))
    for _ in range(2):
        body = ask(client, "admin", "how many courses?")
        assert body["grounded"] is False
    assert llm.calls["summary"] == 2


# ----------------------------------------------------------------------
# PLANNER: SETTINGS ARE SHARED, EXPLANATIONS ARE PER STUDENT
# ----------------------------------------------------------------------


def test_repeated_goals_reuse_the_validated_settings(client, world, use_llm):
    llm = use_llm(CountingLLM(settings={"max_units": 8}))
    first = plan_for(client, "s1", {"goals": "8 units a term"})
    again = plan_for(client, "s1", {"goals": "  8 units   a term"})
    assert llm.calls["settings"] == 1
    assert first["ai"]["settings_cache"] == "miss"
    assert again["ai"]["settings_cache"] == "hit"
    assert again["settings"] == first["settings"]


def test_settings_cache_misses_when_the_prompt_changes():
    cache, llm = llm_cache.LRUCache(), CountingLLM(settings={"max_units": 8})
    planner_ai.parse_goals("8 units", CAT, "fall-26", llm, cache)
    planner_ai.parse_goals("8 units", CAT, "winter-27", llm, cache)
    planner_ai.parse_goals("8 units", CAT, "fall-26", CountingLLM("b"), cache)
    assert llm.calls["settings"] == 2  # the start term is in the prompt


def test_invalid_settings_are_not_cached():
    cache = llm_cache.LRUCache()
    bad = CountingLLM(settings={"include": ["CS 499X"]})
    with pytest.raises(insights.PlanError):
        planner_ai.parse_goals("add robotics", CAT, "fall-26", bad, cache)
    assert len(cache) == 0


def test_two_goals_with_the_same_plan_share_one_explanation(
    client, world, use_llm
):
    llm = use_llm(CountingLLM(settings={}))
    a = plan_for(client, "s1", {"goals": "plan my remaining courses"})
    b = plan_for(client, "s1", {"goals": "no summer classes for me"})
    assert llm.calls["settings"] == 2 and llm.calls["explain"] == 1
    assert b["ai"]["explain_cache"] == "hit" and b["plan"] == a["plan"]


def test_an_explanation_is_never_served_to_another_owner():
    settings = planner.validate_settings({}, CAT, "fall-26")
    plan = planner.make_plan(
        CAT, planner.plan_targets(CAT, "example-core"), set(), settings
    )
    cache, llm = llm_cache.LRUCache(), CountingLLM()
    for owner in (1, 2, 1):
        text, source = planner_ai.explain(
            plan, CAT, llm, cache=cache, owner=owner
        )
        assert source == "ai"
    assert llm.calls["explain"] == 2


def test_an_ungrounded_explanation_is_not_cached():
    settings = planner.validate_settings({}, CAT, "fall-26")
    plan = planner.make_plan(
        CAT, planner.plan_targets(CAT, "example-core"), set(), settings
    )
    cache = llm_cache.LRUCache()
    llm = CountingLLM(explanation="Take CS 999 early.")
    for _ in range(2):
        _, source = planner_ai.explain(plan, CAT, llm, cache=cache, owner=1)
        assert source == "template"
    assert llm.calls["explain"] == 2 and len(cache) == 0


# ----------------------------------------------------------------------
# COST RECORDING IN THE REAL CLIENT
# ----------------------------------------------------------------------


def test_real_client_records_tokens_and_time_per_call():
    reply = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="ok")],
        usage=SimpleNamespace(input_tokens=120, output_tokens=8),
    )
    client = object.__new__(insights.ClaudeClient)  # skip the SDK import
    client.model = "claude-test"
    client.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "ms": 0}
    client._client = SimpleNamespace(
        messages=SimpleNamespace(create=lambda **kw: reply)
    )
    assert client.complete("system", "user") == "ok"
    client.complete("system", "user")
    assert client.usage["calls"] == 2
    assert client.usage["input_tokens"] == 240
    assert client.usage["output_tokens"] == 16
    assert client.last_call["input_tokens"] == 120
