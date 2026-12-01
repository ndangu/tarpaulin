"""JWT signature, claim, and algorithm validation tests.

- The other tests replace verify_jwt with a fake; these run the real one.
- A key pair is made here and Auth0's key fetch is faked -> no network.
- Accepted: an RS256 token for this audience and issuer, not expired.
- Rejected (401): no header, a non-bearer header, an expired token, another
  audience, another issuer, an unknown key, "none" and HS256 (the
  algorithm-confusion attack: a token signed with the public key as an
  HMAC secret).
"""

import time

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

import main


DOMAIN = "tenant.example.auth0.com"
AUDIENCE = "tarpaulin-client"


class FakeRequest:
    def __init__(self, auth=None):
        self.headers = {"Authorization": auth} if auth else {}


class FakeKey:
    def __init__(self, key):
        self.key = key


class FakeJwks:
    """Stands in for PyJWKClient: one known kid, anything else unknown."""

    def __init__(self, public_key):
        self.public_key = public_key

    def get_signing_key_from_jwt(self, token):
        kid = jwt.get_unverified_header(token).get("kid")
        if kid != "k1":
            raise jwt.PyJWKClientError("unknown kid")
        return FakeKey(self.public_key)


@pytest.fixture
def keys(monkeypatch):
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public = private.public_key()
    monkeypatch.setattr(main, "DOMAIN", DOMAIN)
    monkeypatch.setattr(main, "CLIENT_ID", AUDIENCE)
    monkeypatch.setattr(main, "jwks_client", lambda: FakeJwks(public))
    return private, public


def make(private, kid="k1", alg="RS256", **claims):
    body = {
        "sub": "auth0|nhu",
        "aud": AUDIENCE,
        "iss": f"https://{DOMAIN}/",
        "exp": int(time.time()) + 600,
    }
    body.update(claims)
    return jwt.encode(body, private, algorithm=alg, headers={"kid": kid})


def check(token):
    return main.verify_jwt(FakeRequest(f"Bearer {token}"))


def rejected(token_or_request):
    req = (
        token_or_request
        if isinstance(token_or_request, FakeRequest)
        else FakeRequest(f"Bearer {token_or_request}")
    )
    with pytest.raises(main.AuthError) as e:
        main.verify_jwt(req)
    return e.value.status_code == 401


def test_valid_token_returns_its_claims(keys):
    private, _ = keys
    assert check(make(private))["sub"] == "auth0|nhu"


def test_missing_or_malformed_header(keys):
    assert rejected(FakeRequest())
    assert rejected(FakeRequest("Basic abc"))
    assert rejected(FakeRequest("Bearer"))


def test_expired_token(keys):
    private, _ = keys
    assert rejected(make(private, exp=int(time.time()) - 60))


def test_other_audience_or_issuer(keys):
    private, _ = keys
    assert rejected(make(private, aud="someone-else"))
    assert rejected(make(private, iss="https://evil.example.com/"))


def test_unknown_key_id(keys):
    private, _ = keys
    assert rejected(make(private, kid="k2"))


def test_unsigned_token(keys):
    token = jwt.encode(
        {"sub": "auth0|nhu", "aud": AUDIENCE, "iss": f"https://{DOMAIN}/"},
        None,
        algorithm="none",
        headers={"kid": "k1"},
    )
    assert rejected(token)


def test_algorithm_confusion_hs256_with_public_key(keys):
    _, public = keys
    pem = public.public_bytes(
        serialization.Encoding.PEM,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    body = {
        "sub": "auth0|attacker",
        "aud": AUDIENCE,
        "iss": f"https://{DOMAIN}/",
        "exp": int(time.time()) + 600,
    }
    # pyjwt refuses to sign HS256 with a PEM key, so build the token by hand
    import base64
    import hashlib
    import hmac
    import json

    def b64(data):
        return base64.urlsafe_b64encode(data).rstrip(b"=").decode()

    head = b64(json.dumps({"alg": "HS256", "typ": "JWT", "kid": "k1"}).encode())
    payload = b64(json.dumps(body).encode())
    sig = hmac.new(pem, f"{head}.{payload}".encode(), hashlib.sha256).digest()
    assert rejected(f"{head}.{payload}.{b64(sig)}")


def test_tampered_payload(keys):
    private, _ = keys
    head, _, sig = make(private).split(".")
    import base64
    import json

    forged = base64.urlsafe_b64encode(
        json.dumps({"sub": "auth0|admin", "aud": AUDIENCE}).encode()
    ).rstrip(b"=").decode()
    assert rejected(f"{head}.{forged}.{sig}")
