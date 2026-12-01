"""Catalog, scheduling constraints, bounds, and independent plan checks.

- Example tests run on the bundled 30-course OSU sample catalog.
- Hypothesis properties over random cases: every feasible plan passes
  check_plan, never beats the lower bound, and has a reason per course.
- On 3-7 course cases: lower bound <= exhaustive optimum <= plan length,
  and "infeasible" means exhaustive search finds nothing either.
"""

import pytest
from hypothesis import (
    HealthCheck,
    given,
)
from hypothesis import (
    settings as hsettings,
)
from hypothesis import (
    strategies as st,
)

from evals.catalog_gen import optimal_terms, random_case
from tarpaulin import catalog, planner
from tarpaulin.catalog import (
    CatalogError,
    build_catalog,
    next_term,
    normalize_code,
    term_index,
)
from tarpaulin.planner import (
    PlanConflictError,
    Settings,
    SettingsError,
    check_plan,
    make_plan,
    what_if,
)


CAT = catalog.load_default()
CORE = planner.plan_targets(CAT, "example-core")


def make_settings(start_term="fall-26", **kw):
    return planner.validate_settings(kw, CAT, start_term)


def course(code, units=4, prereqs=(), offered=None, **kw):
    row = {
        "code": code,
        "units": units,
        "prereqs": [
            {"any_of": list(p)} if isinstance(p, tuple) else p for p in prereqs
        ],
        **kw,
    }
    if offered:
        row["offered"] = offered
    return row


# ----------------------------------------------------------------------
# CATALOG
# ----------------------------------------------------------------------


def test_osu_catalog_loads_and_core_program_is_known():
    assert len(CAT.courses) == 30
    assert CORE <= set(CAT.courses)
    assert CAT["CS 261"].units == 4 and CAT["CS 321"].units == 3


@pytest.mark.parametrize(
    "rows,msg",
    [
        ([course("CS 101", prereqs=[("CS 999",)])], "not in the catalog"),
        (
            [
                course("CS 101", prereqs=[("CS 102",)]),
                course("CS 102", prereqs=[("CS 101",)]),
            ],
            "loop",
        ),
        ([course("CS 101", units=0)], "units"),
        ([course("CS 101", offered=["autumn"])], "offered"),
        ([course("cs101")], "bad course code"),
        ([course("CS 101"), course("CS 101")], "duplicate"),
    ],
)
def test_bad_catalogs_fail_at_load(rows, msg):
    with pytest.raises(CatalogError, match=msg):
        build_catalog({"courses": rows})


def test_loop_through_an_or_option_is_still_an_error():
    rows = [
        course("CS 101", prereqs=[("CS 103", "CS 104")]),
        course("CS 103"),
        course("CS 104", prereqs=[("CS 101",)]),
    ]
    with pytest.raises(CatalogError, match="loop"):
        build_catalog({"courses": rows})


def test_program_with_unknown_course_is_rejected():
    with pytest.raises(CatalogError, match="program"):
        build_catalog(
            {
                "courses": [course("CS 101")],
                "programs": {"p": {"required": ["CS 102"]}},
            }
        )


def test_codes_and_terms():
    assert normalize_code("cs261") == normalize_code(" CS-261 ") == "CS 261"
    assert next_term("fall-26") == "winter-27"
    assert (
        term_index("winter-27")
        > term_index("fall-26")
        > term_index("summer-26")
    )


# ----------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------


def test_made_up_course_is_rejected_not_planned():
    with pytest.raises(SettingsError, match="not in the catalog"):
        planner.validate_settings({"include": ["CS 499X"]}, CAT, "fall-26")


@pytest.mark.parametrize(
    "raw,msg",
    [
        ({"max_units": 40}, "max_units"),
        ({"max_units": 8, "light_units": 12}, "light_units"),
        ({"light_terms": ["autumn"]}, "light_terms"),
        ({"skip_summer": "yes"}, "skip_summer"),
        ({"end_term": "spring-20"}, "before the start"),
        ({"include": ["CS 427"], "exclude": ["CS 427"]}, "both"),
        ({"student_id": 4}, "unknown keys"),
    ],
)
def test_settings_allow_list(raw, msg):
    with pytest.raises(SettingsError, match=msg):
        planner.validate_settings(raw, CAT, "fall-26")


# ----------------------------------------------------------------------
# PLANNING ON OSU DATA
# ----------------------------------------------------------------------


def test_core_plan_is_valid_and_at_the_lower_bound():
    s = make_settings()
    p = make_plan(CAT, CORE, set(), s)
    assert p.status == "ok"
    assert check_plan(CAT, p.terms, set(), CORE, s) == []
    assert p.term_count == p.lower_bound_terms


def test_missing_prerequisite_is_added_with_the_reason():
    p = make_plan(CAT, CORE, set(), make_settings())
    assert p.added_prereqs == {
        "CS 274": "CS 374"
    }  # the catalog requires it for 374
    assert p.reasons["CS 274"]["prereq_for"] == "CS 374"


def test_order_respects_chains_and_reasons_record_them():
    p = make_plan(CAT, CORE, set(), make_settings())
    at = {c: term_index(t) for c, t in p.placed.items()}
    assert at["CS 161"] < at["CS 162"] < at["CS 261"] < at["CS 325"]
    assert max(at.values()) == at["CS 467"]  # capstone is last
    r = p.reasons["CS 261"]
    assert (
        r["unlocks"] == 7
        and {"code": "CS 162", "term": p.placed["CS 162"]} in r["after"]
    )


def test_unit_limit_and_light_terms():
    s = make_settings(max_units=12, light_terms=["winter"], light_units=4)
    p = make_plan(CAT, CORE, set(), s)
    for t in p.terms:
        assert t["units"] <= (4 if t["term"].startswith("winter") else 12)
    assert check_plan(CAT, p.terms, set(), CORE, s) == []


def test_completed_courses_are_not_replanned():
    done = {"CS 161", "CS 162", "CS 225", "CS 261", "CS 271"}
    p = make_plan(CAT, CORE, done, make_settings(start_term="winter-27"))
    assert not done & set(p.placed)
    assert p.terms[0]["term"] == "winter-27"


def test_corequisite_can_share_a_term():
    done = {"CS 161", "CS 162", "CS 225", "CS 261", "CS 271", "CS 274"}
    p = make_plan(
        CAT, {"CS 374", "CS 370"}, done, make_settings(start_term="winter-27")
    )
    assert (
        p.placed["CS 370"] == p.placed["CS 374"] == "winter-27"
    )  # "may be taken concurrently"


def test_or_group_uses_whichever_option_is_done():
    done = {"CS 161", "CS 162", "CS 225", "CS 261", "CS 362"}
    p = make_plan(CAT, {"CS 464"}, done, make_settings(start_term="spring-27"))
    assert set(p.placed) == {"CS 464"}  # CS 361 is not needed: CS 362 counts


def test_excluding_a_needed_course_is_a_conflict():
    with pytest.raises(PlanConflictError, match="CS 261"):
        make_plan(CAT, CORE, set(), make_settings(exclude=["CS 261"]))


def test_deadline_that_cant_be_met_is_explained():
    p = make_plan(CAT, CORE, set(), make_settings(end_term="spring-27"))
    assert p.status == "late"
    assert (
        "at least" in p.issues[0] and str(p.lower_bound_terms) in p.issues[0]
    )


def test_impossible_unit_limit_is_diagnosed_not_faked():
    cat = build_catalog({"courses": [course("CS 101", units=5)]})
    s = Settings(start_term="fall-26", max_units=4, light_units=4)
    p = make_plan(cat, {"CS 101"}, set(), s)
    assert p.status == "infeasible" and "5 units" in p.issues[0]


def test_summer_only_course_with_summers_off_is_diagnosed():
    cat = build_catalog({"courses": [course("CS 101", offered=["summer"])]})
    p = make_plan(cat, {"CS 101"}, set(), Settings(start_term="fall-26"))
    assert p.status == "infeasible" and "summer" in p.issues[0]


def test_plans_are_deterministic():
    a, b = (
        make_plan(CAT, CORE, set(), make_settings()),
        make_plan(CAT, CORE, set(), make_settings()),
    )
    assert a.public() == b.public()


# ----------------------------------------------------------------------
# WHAT-IF
# ----------------------------------------------------------------------


def test_failing_a_course_pushes_its_chain_back():
    w = what_if(CAT, CORE, set(), make_settings(fail=["CS 261"]))
    moved = {m["code"] for m in w["moved"]}
    assert {"CS 261", "CS 325"} <= moved
    assert w["shift_terms"] >= 1
    after = w["after"]
    assert after.placed["CS 261"] != w["baseline"].placed["CS 261"]


def test_what_if_on_a_course_not_in_the_plan_is_rejected():
    with pytest.raises(SettingsError, match="not in your plan"):
        what_if(CAT, {"CS 161"}, set(), make_settings(fail=["CS 493"]))


# ----------------------------------------------------------------------
# THE CHECKER
# ----------------------------------------------------------------------


def _plan_terms():
    return [
        dict(t, courses=list(t["courses"]))
        for t in make_plan(CAT, CORE, set(), make_settings()).terms
    ]


def test_checker_catches_out_of_order_prerequisites():
    terms = _plan_terms()
    first, last = terms[0], [t for t in terms if t["courses"]][-1]
    first["courses"], last["courses"] = last["courses"], first["courses"]
    assert any(
        "missing a prerequisite" in p
        for p in check_plan(CAT, terms, set(), CORE, make_settings())
    )


def test_checker_catches_overload_offering_duplicate_and_missing():
    s = make_settings()
    terms = _plan_terms()
    terms[0]["courses"] = terms[0]["courses"] + [
        {"code": "CS 391"},
        {"code": "CS 352"},
    ]  # 15 units
    assert any(
        "over the limit" in p for p in check_plan(CAT, terms, set(), CORE, s)
    )
    terms = _plan_terms()
    terms[1]["courses"] = [{"code": "CS 162"}]  # winter: fall-only course
    assert any(
        "isn't offered" in p for p in check_plan(CAT, terms, set(), CORE, s)
    )
    terms = _plan_terms()
    terms[-1]["courses"] = terms[-1]["courses"] + [{"code": "CS 161"}]
    assert any("twice" in p for p in check_plan(CAT, terms, set(), CORE, s))
    terms = _plan_terms()[:-1]
    assert any(
        "never planned" in p for p in check_plan(CAT, terms, set(), CORE, s)
    )


# ----------------------------------------------------------------------
# PROPERTIES
# ----------------------------------------------------------------------

PROPS = hsettings(
    max_examples=400,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)


@PROPS
@given(st.integers(min_value=0, max_value=10**9))
def test_every_feasible_plan_passes_the_checker(seed):
    cat, completed, targets, s = random_case(seed)
    try:
        p = make_plan(cat, targets, completed, s)
    except PlanConflictError:
        return
    if p.status == "infeasible":
        assert p.issues
        return
    assert check_plan(cat, p.terms, completed, targets, s) == []
    assert p.term_count >= p.lower_bound_terms  # the bound is a real bound
    needed = set(p.placed)
    assert set(p.reasons) == needed


@hsettings(max_examples=150, deadline=None)
@given(st.integers(min_value=0, max_value=10**9))
def test_bound_and_greedy_bracket_the_true_optimum(seed):
    cat, completed, targets, s = random_case(seed, n_min=3, n_max=7)
    p = make_plan(cat, targets, completed, s)
    if p.status == "infeasible":
        needed, _ = planner.needed_courses(cat, targets - completed, completed)
        assert optimal_terms(cat, needed, completed, s, horizon=12) is None
        return
    best = optimal_terms(
        cat, set(p.placed), completed, s, horizon=p.term_count + 1
    )
    assert best is not None
    assert p.lower_bound_terms <= best <= p.term_count
