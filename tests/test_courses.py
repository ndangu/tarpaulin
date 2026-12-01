"""Course CRUD, enrollment, and authorization contract tests.

- A bad body is 400 before auth; a non-instructor instructor_id or a
  student in both add and remove is 409.
- Only an admin or the course's own instructor edits enrollment.
"""

from tests.conftest import make_user, token


def setup_users(db):
    make_user(db, "admin-sub", "admin")
    inst = make_user(db, "inst-sub", "instructor")
    make_user(db, "stud-sub", "student")
    return inst


def valid_course(instructor_id):
    return {
        "subject": "CS",
        "number": 493,
        "title": "Cloud Dev",
        "term": "fall-26",
        "instructor_id": instructor_id,
    }


# ----------------------------------------------------------------------
# CREATION + ERROR ORDERING
# ----------------------------------------------------------------------
def test_missing_body_fields_is_400_before_auth(client):
    # 400 is returned even without a token, per the spec's error ordering
    assert client.post("/courses", json={"subject": "CS"}).status_code == 400


def test_non_admin_cannot_create_course(client, db):
    inst = setup_users(db)
    r = client.post(
        "/courses", json=valid_course(inst.key.id), headers=token("inst-sub")
    )
    assert r.status_code == 403


def test_admin_creates_course(client, db):
    inst = setup_users(db)
    r = client.post(
        "/courses", json=valid_course(inst.key.id), headers=token("admin-sub")
    )
    assert r.status_code == 201
    assert r.get_json()["subject"] == "CS" and "id" in r.get_json()


def test_bad_instructor_id_is_409(client, db):
    setup_users(db)
    stud = [u for u in db.data["users"].values() if u["sub"] == "stud-sub"][0]
    # pointing instructor_id at a student is invalid
    r = client.post(
        "/courses", json=valid_course(stud.key.id), headers=token("admin-sub")
    )
    assert r.status_code == 409


# ----------------------------------------------------------------------
# PUBLIC READS
# ----------------------------------------------------------------------
def test_course_list_is_public_and_paginated(client, db):
    inst = setup_users(db)
    for i in range(4):
        c = valid_course(inst.key.id)
        c["subject"] = f"CS{i}"
        client.post("/courses", json=c, headers=token("admin-sub"))
    r = client.get("/courses")  # no token needed
    body = r.get_json()
    assert r.status_code == 200
    assert len(body["courses"]) == 3 and "next" in body  # PAGE_SIZE=3


# ----------------------------------------------------------------------
# ENROLLMENT RBAC: ADMIN OR THE ASSIGNED INSTRUCTOR ONLY
# ----------------------------------------------------------------------
def _make_course(client, db, inst):
    r = client.post(
        "/courses", json=valid_course(inst.key.id), headers=token("admin-sub")
    )
    return r.get_json()["id"]


def test_assigned_instructor_can_edit_enrollment(client, db):
    inst = setup_users(db)
    stud = [u for u in db.data["users"].values() if u["sub"] == "stud-sub"][0]
    cid = _make_course(client, db, inst)
    r = client.patch(
        f"/courses/{cid}/students",
        json={"add": [stud.key.id], "remove": []},
        headers=token("inst-sub"),
    )
    assert r.status_code == 200
    assert client.get(
        f"/courses/{cid}/students", headers=token("inst-sub")
    ).get_json() == [stud.key.id]


def test_other_instructor_cannot_edit_enrollment(client, db):
    inst = setup_users(db)
    make_user(db, "inst2-sub", "instructor")  # does not teach this course
    cid = _make_course(client, db, inst)
    r = client.patch(
        f"/courses/{cid}/students",
        json={"add": [], "remove": []},
        headers=token("inst2-sub"),
    )
    assert r.status_code == 403


def test_same_student_in_add_and_remove_is_409(client, db):
    inst = setup_users(db)
    stud = [u for u in db.data["users"].values() if u["sub"] == "stud-sub"][0]
    cid = _make_course(client, db, inst)
    r = client.patch(
        f"/courses/{cid}/students",
        json={"add": [stud.key.id], "remove": [stud.key.id]},
        headers=token("admin-sub"),
    )
    assert r.status_code == 409
