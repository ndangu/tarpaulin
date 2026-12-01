"""Isolated API fixtures for authentication, Datastore, and model caches.

- db: FakeClient replaces db_client, Entity and PropertyFilter.
- auth: "Bearer good:<sub>" is a valid token for <sub>; anything else
  is a 401.
- No Google Cloud or Auth0 account needed.
- fresh_llm_caches (autouse): empty model caches per test, since the
  fake Datastore reuses ids and a cached answer would carry over.
"""

import os
import sys

import pytest


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import main  # noqa: E402
from tests.fake_datastore import (  # noqa: E402
    Entity,
    FakeClient,
    PropertyFilter,
)


@pytest.fixture(autouse=True)
def fresh_llm_caches(monkeypatch):
    """Give every test empty model caches.

    The fake Datastore reuses ids in every test, so an answer cached in
    one test would otherwise be served in the next.
    """
    from tarpaulin import insights, llm_cache

    monkeypatch.setattr(main, "_plan_cache", insights.PlanCache())
    for name in ("_summary_cache", "_settings_cache", "_explain_cache"):
        monkeypatch.setattr(main, name, llm_cache.LRUCache())


@pytest.fixture
def db(monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr(main, "db_client", lambda: fake)
    # main.py calls datastore.Entity / PropertyFilter and the PropertyFilter
    # import directly
    monkeypatch.setattr(main.datastore, "Entity", Entity)
    monkeypatch.setattr(main, "PropertyFilter", PropertyFilter)
    return fake


@pytest.fixture
def auth(monkeypatch):
    """Make the Authorization header decide the identity.

    'Bearer good:<sub>'  -> a valid token for that subject
    anything else / none -> invalid token (verify_jwt raises 401)
    """

    def fake_verify(req):
        header = req.headers.get("Authorization", "")
        if header.startswith("Bearer good:"):
            return {"sub": header.split("good:", 1)[1]}
        raise main.AuthError(main.ERR_401[0], 401)

    monkeypatch.setattr(main, "verify_jwt", fake_verify)


@pytest.fixture
def client(db, auth):
    main.app.config["TESTING"] = True
    return main.app.test_client()


def make_user(db, sub, role):
    e = Entity(key=db.key(main.USERS))
    e.update({"sub": sub, "role": role})
    db.put(e)
    return e


def token(sub):
    return {"Authorization": f"Bearer good:{sub}"}
