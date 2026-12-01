"""Authentication and role-based access control tests.

- Only admins list users; a user reads their own record, an admin any.
"""

from tests.conftest import make_user, token


def seed(db):
    make_user(db, "admin-sub", "admin")
    make_user(db, "inst-sub", "instructor")
    make_user(db, "stud-sub", "student")


# ----------------------------------------------------------------------
# 401: MISSING OR INVALID TOKEN
# ----------------------------------------------------------------------
def test_no_token_is_401_not_403(client):
    assert client.get("/users").status_code == 401


def test_bad_token_is_401(client):
    assert (
        client.get(
            "/users", headers={"Authorization": "Bearer nope"}
        ).status_code
        == 401
    )


# ----------------------------------------------------------------------
# 403: VALID TOKEN, WRONG ROLE
# ----------------------------------------------------------------------
def test_valid_but_non_admin_listing_users_is_403(client, db):
    seed(db)
    assert client.get("/users", headers=token("inst-sub")).status_code == 403
    assert client.get("/users", headers=token("stud-sub")).status_code == 403


def test_admin_can_list_users(client, db):
    seed(db)
    r = client.get("/users", headers=token("admin-sub"))
    assert r.status_code == 200 and len(r.get_json()) == 3


def test_user_can_read_own_record_but_not_others(client, db):
    seed(db)
    inst = [u for u in db.data["users"].values() if u["sub"] == "inst-sub"][0]
    stud = [u for u in db.data["users"].values() if u["sub"] == "stud-sub"][0]
    assert (
        client.get(
            f"/users/{inst.key.id}", headers=token("inst-sub")
        ).status_code
        == 200
    )
    assert (
        client.get(
            f"/users/{stud.key.id}", headers=token("inst-sub")
        ).status_code
        == 403
    )


def test_admin_can_read_any_user(client, db):
    seed(db)
    stud = [u for u in db.data["users"].values() if u["sub"] == "stud-sub"][0]
    assert (
        client.get(
            f"/users/{stud.key.id}", headers=token("admin-sub")
        ).status_code
        == 200
    )
