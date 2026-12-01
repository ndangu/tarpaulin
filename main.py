"""Flask API for course management, authorization, insights, and planning.

Routes:
- /users (login, list, one user), avatars, /courses and enrollment: the
  13 course-management endpoints (Auth0 JWT, Datastore, avatars in
  Cloud Storage).
- /insights/ask, /catalog, /users/:id/completed, /planner/plan and
  /planner/whatif: the AI insights and the degree planner.

Rules:
- Error order: malformed body 400 -> token 401 -> role or owner 403 ->
  the route's own 404, 409 or 422. Where the API spec says so, a
  missing resource is 403, not 404.
- load_scoped_courses pushes the caller's scope into the Datastore
  query; the insights executor checks it again.
- planning_subject: a student plans only for themselves, an instructor
  for a student in a course they teach, an admin for any student.
- Every plan is re-checked by check_plan before it leaves; a violation
  is a 500 listing it, never a returned plan.
- Model outage -> 503 with Retry-After: 5. Plans without goals need no
  model; explicit settings override the model's.
- GCP clients are made on first use -> importing never contacts Google
  Cloud, and tests swap in fakes.
- Four in-process caches (llm_cache.py): plans and settings shared;
  summaries and explanations per owner (for a plan, the student it is
  for). Responses say whether each AI step was a cache hit.
"""

import io
import logging
import os
import time
import uuid
from dataclasses import replace as dc_replace
from datetime import date

import jwt
import requests
from flask import Flask, jsonify, request, send_file
from google.cloud import datastore, storage
from google.cloud.datastore.query import PropertyFilter

from tarpaulin import catalog, insights, llm_cache, planner, planner_ai


app = Flask(__name__)

# GCP clients are created lazily and cached, so importing this module (e.g. in
# tests) never contacts Google Cloud. tests replace db_client()/gcs_client()
# with fakes.
_db_client = None
_gcs_client = None
_jwks_client = None


def db_client():
    """Return the Datastore client, created on first use.

    Importing this module never contacts Google Cloud; tests replace this
    function with a fake.
    """
    global _db_client
    if _db_client is None:
        _db_client = datastore.Client()
    return _db_client


def gcs_client():
    """Return the Cloud Storage client, created on first use."""
    global _gcs_client
    if _gcs_client is None:
        _gcs_client = storage.Client()
    return _gcs_client


# ----------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------

# secrets and deployment-specific values come from the environment so they are
# not committed to source control. auth0 values are required for the live login
# route.
CLIENT_ID = os.environ.get("AUTH0_CLIENT_ID", "")
CLIENT_SECRET = os.environ.get("AUTH0_CLIENT_SECRET", "")
DOMAIN = os.environ.get("AUTH0_DOMAIN", "")
ALGORITHMS = ["RS256"]
PHOTO_BUCKET = os.environ.get("PHOTO_BUCKET", "")

USERS = "users"
COURSES = "courses"
PAGE_SIZE = 3
COURSE_FIELDS = ["subject", "number", "title", "term", "instructor_id"]

# standard API error responses
ERR_400 = ({"Error": "The request body is invalid"}, 400)
ERR_401 = ({"Error": "Unauthorized"}, 401)
ERR_403 = ({"Error": "You don't have permission on this resource"}, 403)
ERR_404 = ({"Error": "Not found"}, 404)
ERR_409_INSTRUCTOR = ({"Error": "The value of instructor_id is invalid"}, 409)
ERR_409_ENROLLMENT = ({"Error": "Enrollment data is invalid"}, 409)


log = logging.getLogger("tarpaulin")


# ----------------------------------------------------------------------
# AUTHENTICATION HELPERS
# ----------------------------------------------------------------------


class AuthError(Exception):
    """A failed authentication, raised as a 401 response."""

    def __init__(self, error, status_code):
        """Store the JSON error body and its status code."""
        super().__init__(error, status_code)
        self.error = error
        self.status_code = status_code


@app.errorhandler(AuthError)
def handle_auth_error(ex):
    """Turn an AuthError into its JSON response."""
    return jsonify(ex.error), ex.status_code


def jwks_client():
    """Return the client for Auth0's signing keys, created on first use.

    - Keys are fetched over https and cached -> not one fetch per request.
    - A 10 s timeout -> a slow Auth0 cannot hang a request forever.
    """
    global _jwks_client
    if _jwks_client is None:
        _jwks_client = jwt.PyJWKClient(
            "https://" + DOMAIN + "/.well-known/jwks.json",
            cache_keys=True,
            timeout=10,
        )
    return _jwks_client


def verify_jwt(req):
    """Verify the request's bearer token against Auth0's public keys.

    Returns:
        the decoded JWT payload.

    Raises:
        AuthError: 401 if the token is missing, malformed, signed by an
            unknown key, expired, or for another audience.
    """
    auth = req.headers.get("Authorization", None)
    if not auth:
        raise AuthError(ERR_401[0], 401)
    parts = auth.split()
    if parts[0].lower() != "bearer" or len(parts) != 2:
        raise AuthError(ERR_401[0], 401)
    token = parts[1]
    try:
        # the key is picked by the token's kid; RS256 only -> a token
        # signed with "none" or a shared secret is rejected
        signing_key = jwks_client().get_signing_key_from_jwt(token)
        payload = jwt.decode(
            token,
            signing_key.key,
            algorithms=ALGORITHMS,
            audience=CLIENT_ID,
            issuer="https://" + DOMAIN + "/",
        )
    except jwt.PyJWTError as e:
        raise AuthError(ERR_401[0], 401) from e
    return payload


def current_user(req):
    """Verify the token and return the matching user entity.

    Returns:
        the `users` entity whose `sub` matches the token; None if no user
        has that `sub`.

    Raises:
        AuthError: 401 if the token is invalid.
    """
    payload = verify_jwt(req)
    q = db_client().query(kind=USERS)
    q.add_filter(filter=PropertyFilter("sub", "=", payload["sub"]))
    res = list(q.fetch())
    return res[0] if res else None


def host():
    """Return the base URL of this request, ending in "/"."""
    return request.host_url  # request.host_url already ends with "/"


def user_repr(user):
    """Build a user's JSON: id, role, sub, avatar link and courses.

    Instructors list the courses they teach; students, the courses they're
    enrolled in.
    """
    uid = user.key.id
    out = {"id": uid, "role": user["role"], "sub": user["sub"]}
    if user.get("avatar_filename"):
        out["avatar_url"] = host() + USERS + "/" + str(uid) + "/avatar"
    if user["role"] in ("instructor", "student"):
        prop = (
            "instructor_id" if user["role"] == "instructor" else "enrollment"
        )
        q = db_client().query(kind=COURSES)
        q.add_filter(filter=PropertyFilter(prop, "=", uid))
        out["courses"] = [
            host() + COURSES + "/" + str(c.key.id) for c in q.fetch()
        ]
    return out


def course_repr(course):
    """Build a course's JSON, with its id and self link."""
    cid = course.key.id
    d = {f: course[f] for f in COURSE_FIELDS}
    d["id"] = cid
    d["self"] = host() + COURSES + "/" + str(cid)
    return d


# ----------------------------------------------------------------------
# USER ENDPOINTS
# ----------------------------------------------------------------------


@app.route("/" + USERS + "/login", methods=["POST"])
def login():
    """POST /users/login: exchange a username and password for a token.

    Public route. 400 if a field is missing; 401 if Auth0 rejects the
    login.
    """
    content = request.get_json(silent=True)
    if not content or "username" not in content or "password" not in content:
        return ERR_400
    body = {
        "grant_type": "password",
        "username": content["username"],
        "password": content["password"],
        "client_id": CLIENT_ID,
        "client_secret": CLIENT_SECRET,
        "scope": "openid",
    }
    r = requests.post(
        "https://" + DOMAIN + "/oauth/token",
        json=body,
        headers={"content-type": "application/json"},
        timeout=10,
    )
    if r.status_code != 200:
        return ERR_401
    return (
        {"token": r.json()["id_token"]},
        200,
        {"Content-Type": "application/json"},
    )


@app.route("/" + USERS, methods=["GET"])
def get_all_users():
    """GET /users: list every user's id, role and sub (admin only)."""
    me = current_user(request)  # raises 401 on invalid JWT
    if me is None or me["role"] != "admin":
        return ERR_403
    users = db_client().query(kind=USERS).fetch()
    return jsonify(
        [{"id": u.key.id, "role": u["role"], "sub": u["sub"]} for u in users]
    ), 200


@app.route("/" + USERS + "/<int:user_id>", methods=["GET"])
def get_user(user_id):
    """GET /users/:id: one user's details (admin or that user).

    A missing user returns 403, not 404, per the API spec.
    """
    me = current_user(request)  # raises 401 on invalid JWT
    if me is None:
        return ERR_403
    if me["role"] != "admin" and me.key.id != user_id:
        return ERR_403
    user = db_client().get(db_client().key(USERS, user_id))
    if user is None:  # valid JWT, but path user is missing
        return ERR_403
    return user_repr(user), 200


@app.route("/" + USERS + "/<int:user_id>/avatar", methods=["POST"])
def post_avatar(user_id):
    """POST /users/:id/avatar: upload or replace a user's avatar.

    A missing file returns 400 before the auth checks, per the API spec.
    The old image is deleted from the bucket when it's replaced.
    """
    if "file" not in request.files:  # 400 before auth checks
        return ERR_400
    me = current_user(request)  # raises 401 on invalid JWT
    if me is None or me.key.id != user_id:
        return ERR_403
    file_obj = request.files["file"]
    filename = str(uuid.uuid4()) + ".png"  # random blob name per spec
    storage_client = gcs_client()
    bucket = storage_client.get_bucket(PHOTO_BUCKET)
    blob = bucket.blob(filename)
    file_obj.seek(0)
    blob.upload_from_file(file_obj)
    user = db_client().get(db_client().key(USERS, user_id))
    old = user.get("avatar_filename")
    if old and old != filename:  # delete replaced avatar blob
        try:
            bucket.blob(old).delete()
        except Exception:
            # the new avatar is already saved; a stale blob only costs storage
            log.warning("could not delete old avatar %s", old)
    user["avatar_filename"] = filename
    db_client().put(user)
    return {"avatar_url": host() + USERS + "/" + str(user_id) + "/avatar"}, 200


@app.route("/" + USERS + "/<int:user_id>/avatar", methods=["GET"])
def get_avatar(user_id):
    """GET /users/:id/avatar: download a user's avatar (that user only).

    404 if the user has no avatar.
    """
    me = current_user(request)  # raises 401 on invalid JWT
    if me is None or me.key.id != user_id:
        return ERR_403
    user = db_client().get(db_client().key(USERS, user_id))
    if not user.get("avatar_filename"):
        return ERR_404
    storage_client = gcs_client()
    bucket = storage_client.get_bucket(PHOTO_BUCKET)
    blob = bucket.blob(user["avatar_filename"])
    file_obj = io.BytesIO()
    blob.download_to_file(file_obj)
    file_obj.seek(0)
    return send_file(
        file_obj, mimetype="image/x-png", download_name=user["avatar_filename"]
    )


@app.route("/" + USERS + "/<int:user_id>/avatar", methods=["DELETE"])
def delete_avatar(user_id):
    """DELETE /users/:id/avatar: remove a user's avatar (that user only).

    404 if the user has no avatar.
    """
    me = current_user(request)  # raises 401 on invalid JWT
    if me is None or me.key.id != user_id:
        return ERR_403
    user = db_client().get(db_client().key(USERS, user_id))
    if not user.get("avatar_filename"):
        return ERR_404
    storage_client = gcs_client()
    bucket = storage_client.get_bucket(PHOTO_BUCKET)
    bucket.blob(user["avatar_filename"]).delete()
    del user["avatar_filename"]
    db_client().put(user)
    return "", 204


# ----------------------------------------------------------------------
# COURSE ENDPOINTS
# ----------------------------------------------------------------------


@app.route("/" + COURSES, methods=["POST"])
def create_course():
    """POST /courses: create a course (admin only).

    Error order: 400 missing fields, 401 auth, 403 role, 409 instructor_id
    that is not an instructor.
    """
    content = request.get_json(silent=True) or {}
    if any(f not in content for f in COURSE_FIELDS):
        # 400 before auth checks
        return ERR_400
    me = current_user(request)  # 401
    if me is None or me["role"] != "admin":
        return ERR_403
    inst = db_client().get(db_client().key(USERS, content["instructor_id"]))
    if inst is None or inst["role"] != "instructor":
        # invalid instructor id
        return ERR_409_INSTRUCTOR
    course = datastore.Entity(key=db_client().key(COURSES))
    course.update({f: content[f] for f in COURSE_FIELDS})
    course["enrollment"] = []
    db_client().put(course)
    return course_repr(course), 201


@app.route("/" + COURSES, methods=["GET"])
def get_all_courses():
    """GET /courses: list courses sorted by subject, a page at a time.

    Public route. Takes `offset` and `limit` (default 3) and adds a `next`
    link when the page is full. Enrollment is left out of the list view.
    """
    offset = int(request.args.get("offset", 0))
    limit = int(request.args.get("limit", PAGE_SIZE))
    q = db_client().query(kind=COURSES)
    q.order = ["subject"]
    results = list(q.fetch(limit=limit, offset=offset))
    items = []
    for c in results:
        d = {f: c[f] for f in COURSE_FIELDS}
        # omit enrollment from the list view
        d["id"] = c.key.id
        d["self"] = host() + COURSES + "/" + str(c.key.id)
        items.append(d)
    out = {"courses": items}
    if len(results) == limit:
        out["next"] = (
            host()
            + COURSES
            + "?limit="
            + str(limit)
            + "&offset="
            + str(offset + limit)
        )
    return out, 200


@app.route("/" + COURSES + "/<int:course_id>", methods=["GET"])
def get_course(course_id):
    """GET /courses/:id: one course's details (public)."""
    course = db_client().get(db_client().key(COURSES, course_id))
    if course is None:
        return ERR_404
    return course_repr(course), 200


@app.route("/" + COURSES + "/<int:course_id>", methods=["PATCH"])
def update_course(course_id):
    """PATCH /courses/:id: update some of a course's fields (admin only).

    Error order: 401 auth, 403 role or missing course, 409 instructor_id
    that is not an instructor.
    """
    me = current_user(request)  # 401
    course = db_client().get(db_client().key(COURSES, course_id))
    if course is None or me is None or me["role"] != "admin":
        # admin-only route also covers missing course
        return ERR_403
    content = request.get_json(silent=True) or {}
    if "instructor_id" in content:
        inst = db_client().get(
            db_client().key(USERS, content["instructor_id"])
        )
        if inst is None or inst["role"] != "instructor":
            # invalid instructor id
            return ERR_409_INSTRUCTOR
    for f in COURSE_FIELDS:
        if f in content:
            course[f] = content[f]
    db_client().put(course)
    return course_repr(course), 200


@app.route("/" + COURSES + "/<int:course_id>", methods=["DELETE"])
def delete_course(course_id):
    """DELETE /courses/:id: delete a course (admin only).

    A missing course returns 403, per the API spec.
    """
    me = current_user(request)  # 401
    course = db_client().get(db_client().key(COURSES, course_id))
    if course is None or me is None or me["role"] != "admin":
        # admin-only route
        return ERR_403
    db_client().delete(db_client().key(COURSES, course_id))
    return "", 204


@app.route("/" + COURSES + "/<int:course_id>/students", methods=["PATCH"])
def update_enrollment(course_id):
    """PATCH /courses/:id/students: add and remove students.

    Admin or the course's instructor only. Error order: 401 auth, 403
    permission or missing course, 409 when an id is in both lists or is not
    a student. Adding an enrolled student or removing one who is not
    enrolled is allowed.
    """
    me = current_user(request)  # 401
    course = db_client().get(db_client().key(COURSES, course_id))
    if course is None or me is None:  # missing course or user
        return ERR_403
    is_admin = me["role"] == "admin"
    is_course_instructor = (
        me["role"] == "instructor" and course["instructor_id"] == me.key.id
    )
    if not (is_admin or is_course_instructor):
        return ERR_403
    content = request.get_json(silent=True) or {}
    add = content.get("add", [])
    remove = content.get("remove", [])
    if set(add) & set(remove):  # same student in add/remove
        return ERR_409_ENROLLMENT
    for sid in set(add) | set(remove):  # each id must be a student
        u = db_client().get(db_client().key(USERS, sid))
        if u is None or u["role"] != "student":
            return ERR_409_ENROLLMENT
    enrolled = set(course.get("enrollment", []))
    enrolled = (enrolled | set(add)) - set(remove)
    # allow duplicate adds and not-enrolled removes
    course["enrollment"] = list(enrolled)
    db_client().put(course)
    return "", 200


@app.route("/" + COURSES + "/<int:course_id>/students", methods=["GET"])
def get_enrollment(course_id):
    """GET /courses/:id/students: the course's student ids.

    Admin or the course's instructor only.
    """
    me = current_user(request)  # 401
    course = db_client().get(db_client().key(COURSES, course_id))
    if course is None or me is None:  # missing course or user
        return ERR_403
    is_admin = me["role"] == "admin"
    is_course_instructor = (
        me["role"] == "instructor" and course["instructor_id"] == me.key.id
    )
    if not (is_admin or is_course_instructor):
        return ERR_403
    return jsonify(course.get("enrollment", [])), 200


# ----------------------------------------------------------------------
# AI INSIGHTS ("ASK YOUR COURSE DATA", SEE INSIGHTS.PY)
# ----------------------------------------------------------------------

_llm = None
# model answers kept in this process (see llm_cache.py for the rules). plans
# and settings are shared; summaries and explanations are keyed per owner.
_plan_cache = insights.PlanCache()
_summary_cache = llm_cache.LRUCache()
_settings_cache = llm_cache.LRUCache()
_explain_cache = llm_cache.LRUCache()


def insights_llm():
    """Return the model client, created on first use.

    Tests replace this function with a fake model.
    """
    global _llm
    if _llm is None:
        _llm = insights.ClaudeClient()
    return _llm


def load_scoped_courses(scope):
    """Fetch only the courses the caller may see.

    The permission filter is pushed into the Datastore query, and the
    executor checks it again.
    """
    q = db_client().query(kind=COURSES)
    if scope.instructor_id is not None:
        q.add_filter(
            filter=PropertyFilter("instructor_id", "=", scope.instructor_id)
        )
    if scope.student_id is not None:
        q.add_filter(
            filter=PropertyFilter("enrollment", "=", scope.student_id)
        )
    return [dict(c, id=c.key.id) for c in q.fetch()]


@app.route("/insights/ask", methods=["POST"])
def ask_insights():
    """POST /insights/ask: answer a question about the caller's courses.

    Any signed-in user; answers cover only their own scope. Error order:
    400 body, 401 auth, 403 unknown user, 422 a question that cannot become
    a query, 503 model unavailable (fail fast; the client may retry).
    """
    content = request.get_json(silent=True) or {}
    question = content.get("question")
    if (
        not isinstance(question, str)
        or not question.strip()
        or len(question) > insights.MAX_QUESTION_CHARS
    ):
        return ERR_400
    me = current_user(request)  # 401
    if me is None:
        return ERR_403
    started = time.perf_counter()
    try:
        llm = insights_llm()  # raises LLMUnavailableError if not configured
        ans = insights.answer(
            question,
            me,
            load_scoped_courses,
            llm,
            cache=_plan_cache,
            with_summary=content.get("summary", True) is not False,
            summary_cache=_summary_cache,
        )
    except insights.PlanError as e:
        log.info("insights plan_rejected user=%s err=%s", me.key.id, e)
        return {
            "Error": "Could not turn that question into a query",
            "detail": str(e),
        }, 422
    except insights.LLMUnavailableError:
        log.warning("insights llm_unavailable user=%s", me.key.id)
        return (
            {"Error": "The AI service is unavailable; please retry"},
            503,
            {"Retry-After": "5"},
        )
    total = round((time.perf_counter() - started) * 1000, 1)
    log.info(
        "insights ok user=%s role=%s metric=%s cache=%s summary_cache=%s "
        "grounded=%s ms=%s",
        me.key.id,
        me["role"],
        ans.plan["metric"],
        ans.planner.get("cache"),
        ans.planner.get("summary_cache"),
        ans.grounded,
        total,
    )
    return {
        "question": question,
        "scope": ans.scope,
        "plan": ans.plan,
        "result": ans.result,
        "summary": ans.summary,
        "grounded": ans.grounded,
        "timings_ms": {**ans.timings_ms, "total": total},
        "planner": ans.planner,
    }, 200


# ----------------------------------------------------------------------
# DEGREE PLANNER (CATALOG.PY, PLANNER.PY, PLANNER_AI.PY)
# ----------------------------------------------------------------------


# the plan itself is built by deterministic code and re-verified by an
# independent checker before it is returned. the AI only (1) turns free-text
# goals into settings and (2) explains the finished plan from the facts the
# planner recorded.
def upcoming_term(today: date | None = None) -> str:
    """Return the next term to plan from.

    OSU runs quarters: winter, spring, summer, fall.
    """
    today = today or date.today()
    yy, m = today.year % 100, today.month
    if m <= 3:
        return f"spring-{yy:02d}"
    if m <= 6:
        return f"summer-{yy:02d}"
    if m <= 9:
        return f"fall-{yy:02d}"
    return f"winter-{(yy + 1) % 100:02d}"


def _code_list(value):
    """Validate a list of course codes against the catalog.

    Returns:
        the codes, normalized ("cs261" becomes "CS 261").

    Raises:
        ValueError: If it is not a list of strings, or a code is not in the
            catalog.
    """
    if value is None:
        return []
    if not isinstance(value, list) or not all(
        isinstance(x, str) for x in value
    ):
        raise ValueError("must be a list of course codes")
    cat = catalog.load_default()
    codes = [catalog.normalize_code(x) for x in value]
    unknown = [c for c in codes if c not in cat]
    if unknown:
        raise ValueError(f"not in the catalog: {unknown}")
    return codes


def planning_subject(me, student_id):
    """Decide who the plan is for, from the caller's role.

    A student may plan only for themselves; an instructor, for a student in
    one of their courses (an advisor view); an admin, for any student.

    Returns:
        (student entity or None, error response or None).
    """
    if student_id is None or (
        me["role"] == "student" and student_id == me.key.id
    ):
        return (me if me["role"] == "student" else None), None
    if not isinstance(student_id, int) or isinstance(student_id, bool):
        return None, ERR_400
    if me["role"] == "student":
        return None, ERR_403
    student = db_client().get(db_client().key(USERS, student_id))
    if student is None or student.get("role") != "student":
        return None, ERR_404 if me["role"] == "admin" else ERR_403
    if me["role"] == "instructor":
        q = db_client().query(kind=COURSES)
        q.add_filter(filter=PropertyFilter("instructor_id", "=", me.key.id))
        q.add_filter(filter=PropertyFilter("enrollment", "=", student_id))
        if not list(q.fetch(limit=1)):
            return None, ERR_403
    return student, None


@app.route("/catalog", methods=["GET"])
def get_catalog():
    """GET /catalog: the courses, prerequisites and terms the planner uses.

    Public route.
    """
    cat = catalog.load_default()
    return {
        "name": cat.name,
        "programs": {
            k: {"label": v.get("label", k), "required": v["required"]}
            for k, v in cat.programs.items()
        },
        "courses": cat.public(),
    }, 200


@app.route("/" + USERS + "/<int:user_id>/completed", methods=["PUT"])
def put_completed(user_id):
    """PUT /users/:id/completed: set a student's finished courses.

    That student or an admin. 400 if a code is not in the catalog.
    """
    content = request.get_json(silent=True) or {}
    me = current_user(request)  # 401
    if me is None or not (me["role"] == "admin" or me.key.id == user_id):
        return ERR_403
    user = db_client().get(db_client().key(USERS, user_id))
    if user is None or user.get("role") != "student":
        return ERR_404
    try:
        user["completed"] = sorted(set(_code_list(content.get("completed"))))
    except ValueError as e:
        return {"Error": "The request body is invalid", "detail": str(e)}, 400
    db_client().put(user)
    return {"id": user_id, "completed": user["completed"]}, 200


def _run_planner(content, me, require_fail=False):
    """Build, check and explain a plan; shared by /plan and /whatif.

    The plan comes from deterministic code, and an independent checker
    re-verifies it before it leaves the server. The model only turns
    free-text goals into settings and words the finished plan.

    Args:
        content: the request body.
        me: the signed-in user.
        require_fail: True for /whatif, which needs `settings.fail`.

    Returns:
        a Flask response tuple.
    """
    cat = catalog.load_default()
    started = time.perf_counter()
    goals = content.get("goals")
    if goals is not None and (
        not isinstance(goals, str)
        or not goals.strip()
        or len(goals) > planner_ai.MAX_GOALS_CHARS
    ):
        return ERR_400
    raw_settings = content.get("settings") or {}
    start = content.get("start_term") or upcoming_term()
    try:
        catalog.parse_term(start)
        program = content.get("program", "example-core")
        targets = planner.plan_targets(cat, program) | set(
            _code_list(content.get("targets"))
        )
    except (ValueError, planner.SettingsError) as e:
        return {"Error": "The request body is invalid", "detail": str(e)}, 400

    student, err = planning_subject(me, content.get("student_id"))
    if err:
        return err
    try:
        if student is not None and student.key.id != me.key.id:
            completed = set(
                student.get("completed", [])
            )  # another student: their record
        elif "completed" in content:
            completed = set(_code_list(content.get("completed")))
        else:
            completed = set((student or {}).get("completed", []))
    except ValueError as e:
        return {"Error": "The request body is invalid", "detail": str(e)}, 400

    timings, ai = {}, {}
    try:
        if goals:
            t0 = time.perf_counter()
            settings, info = planner_ai.parse_goals(
                goals, cat, start, insights_llm(), _settings_cache
            )
            timings["settings_ai"] = round(
                (time.perf_counter() - t0) * 1000, 1
            )
            ai["settings_attempts"] = info["attempts"]
            ai["settings_cache"] = info.get("cache")
            if raw_settings:  # explicit fields win over the model's guesses
                merged = {**settings.public(), **raw_settings}
                merged.pop("start_term", None)
                settings = planner.validate_settings(merged, cat, start)
        else:
            settings = planner.validate_settings(raw_settings, cat, start)
    except planner_ai.PlanError as e:
        return {
            "Error": "Could not turn those goals into settings",
            "detail": str(e),
        }, 422
    except planner.SettingsError as e:
        return {"Error": "The settings are invalid", "detail": str(e)}, 400
    except insights.LLMUnavailableError:
        return (
            {"Error": "The AI service is unavailable; please retry"},
            503,
            {"Retry-After": "5"},
        )

    if require_fail and not settings.fail:
        return {
            "Error": "The request body is invalid",
            "detail": (
                "a what-if needs settings.fail (or goals like "
                "'what if I fail CS 261?')"
            ),
        }, 400

    t0 = time.perf_counter()
    try:
        if settings.fail:
            w = planner.what_if(cat, targets, completed, settings)
            plan, baseline = (w["after"] or w["baseline"]), w["baseline"]
            check_completed = w.get("passed", completed)
            whatif = {
                "failed": list(settings.fail),
                "failed_in": w.get("failed_in"),
                "restart_term": w.get("restart_term"),
                "moved": w["moved"],
                "shift_terms": w["shift_terms"],
                "baseline_finish_term": baseline.finish_term,
                "baseline_terms": baseline.public()["terms"],
            }
            check_start = w.get("restart_term") or settings.start_term
        else:
            plan, whatif, check_completed = (
                planner.make_plan(cat, targets, completed, settings),
                None,
                completed,
            )
            check_start = settings.start_term
    except planner.PlanConflictError as e:
        return {
            "Error": "These settings can't be planned",
            "detail": str(e),
        }, 422
    except planner.SettingsError as e:
        return {"Error": "The settings are invalid", "detail": str(e)}, 400
    timings["plan"] = round((time.perf_counter() - t0) * 1000, 2)

    # every plan is re-verified by the independent checker before it leaves the
    # server.
    violations = []
    if plan.status != "infeasible":
        violations = planner.check_plan(
            cat,
            plan.terms,
            check_completed,
            (targets | set(settings.include)) - check_completed,
            dc_replace(settings, start_term=check_start),
        )
    if violations:
        log.error("planner check_failed violations=%s", violations)
        return {
            "Error": "The planner produced an invalid plan",
            "violations": violations,
        }, 500

    explanation, source = None, None
    if content.get("explain", True) is not False:
        t0 = time.perf_counter()
        try:
            llm = insights_llm()
        except insights.LLMUnavailableError:
            llm = None
        explain_info = {}
        explanation, source = planner_ai.explain(
            plan,
            cat,
            llm,
            {"what_if": whatif} if whatif else None,
            cache=_explain_cache,
            owner=(student or me).key.id,  # whose plan it is
            info=explain_info,
        )
        ai["explain_cache"] = explain_info.get("cache")
        timings["explain"] = round((time.perf_counter() - t0) * 1000, 1)
    timings["total"] = round((time.perf_counter() - started) * 1000, 1)
    log.info(
        "planner ok user=%s status=%s terms=%s bound=%s source=%s ms=%s",
        me.key.id,
        plan.status,
        plan.term_count,
        plan.lower_bound_terms,
        source,
        timings["total"],
    )
    return {
        "student_id": student.key.id if student is not None else None,
        "settings": settings.public(),
        "plan": plan.public(),
        "what_if": whatif,
        "checked": True,
        "explanation": explanation,
        "explanation_source": source,
        "ai": ai,
        "timings_ms": timings,
    }, 200


@app.route("/planner/plan", methods=["POST"])
def post_plan():
    """POST /planner/plan: a term-by-term plan to graduation.

    Any signed-in user; see `planning_subject` for who can plan for whom.
    Error order: 400 body, 401 auth, 403/404 subject, 422 settings that
    cannot be planned, 503 model unavailable.
    """
    content = request.get_json(silent=True)
    if not isinstance(content, dict):
        return ERR_400
    me = current_user(request)  # 401
    if me is None:
        return ERR_403
    return _run_planner(content, me)


@app.route("/planner/whatif", methods=["POST"])
def post_whatif():
    """POST /planner/whatif: the same plan if a course is failed.

    Like /planner/plan, but `settings.fail` (or goals like "what if I fail
    CS 261?") is required.
    """
    content = request.get_json(silent=True)
    if not isinstance(content, dict):
        return ERR_400
    me = current_user(request)
    if me is None:
        return ERR_403
    return _run_planner(content, me, require_fail=True)


if __name__ == "__main__":
    # debug only when asked for: the werkzeug debugger runs arbitrary code
    app.run(
        host="127.0.0.1",
        port=8080,
        debug=os.environ.get("FLASK_DEBUG") == "1",
    )
