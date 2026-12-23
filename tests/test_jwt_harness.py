"""Offline tests for scripts/jwt_harness.py recovery logic. No Couchbase cluster is needed."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import jwt_harness  # noqa: E402

ORIGINAL = {"enabled": False, "issuers": []}


class FakeAdmin:
    """Records cluster changes; ``fail_on`` names a method that raises, to simulate a failed step."""

    base_url = "http://fake:8091"

    def __init__(self, settings=None, users=(), oauth=False, fail_on=None):
        self.settings = json.loads(json.dumps(settings if settings is not None else ORIGINAL))
        self.users = set(users)
        self.oauth = oauth
        self.fail_on = fail_on

    def _maybe_fail(self, name):
        if self.fail_on == name:
            raise SystemExit(f"error: {name} failed")

    def server_version(self):
        return "8.5.0"

    def get_jwt_settings(self):
        return json.loads(json.dumps(self.settings))

    def put_jwt_settings(self, settings):
        self._maybe_fail("put_jwt_settings")
        self.settings = json.loads(json.dumps(settings))

    def delete_jwt_settings(self):
        self.settings = dict(ORIGINAL)

    def oauth_bearer_enabled(self):
        return self.oauth

    def set_oauth_bearer_enabled(self, enabled):
        self.oauth = enabled

    def put_external_user(self, name, roles):
        self._maybe_fail("put_external_user")
        self.users.add(name)

    def delete_external_user(self, name):
        if name not in self.users:
            return False
        self.users.discard(name)
        return True


@pytest.fixture
def harness(tmp_path, monkeypatch):
    monkeypatch.setenv("COUCHBASE_JWT_HARNESS_STATE", str(tmp_path / "state.json"))
    admins = []

    def use(admin):
        admins.append(admin)
        monkeypatch.setattr(jwt_harness.Admin, "from_env", classmethod(lambda cls: admin))
        return admin

    return use


def run(*argv):
    return jwt_harness.main(list(argv))


def test_failed_setup_leaves_state_that_teardown_can_undo(harness):
    admin = harness(FakeAdmin(fail_on="put_external_user"))
    with pytest.raises(SystemExit):
        run("setup", "--bucket", "b")

    state = jwt_harness.load_state()
    assert state["original_settings"] == ORIGINAL
    assert state["oauth_bearer_enabled"] is False
    assert admin.oauth is True  # changed before the failure

    admin.fail_on = None
    run("teardown")
    assert admin.settings == ORIGINAL
    assert admin.oauth is False
    assert jwt_harness.load_state() is None


def test_teardown_retry_skips_users_already_deleted(harness):
    admin = harness(FakeAdmin())
    run("setup", "--bucket", "b")
    admin.users.discard(jwt_harness.subject_for("full"))  # removed by an earlier, interrupted teardown

    run("teardown")
    assert admin.users == set()
    assert admin.settings == ORIGINAL
    assert jwt_harness.load_state() is None


def test_teardown_leaves_settings_alone_when_issuer_was_never_registered(harness):
    other = {"enabled": True, "issuers": [{"name": "someone-else", "sharedSecret": "********"}]}
    admin = harness(FakeAdmin(settings=other, oauth=True, fail_on="put_jwt_settings"))
    with pytest.raises(SystemExit):
        run("setup", "--bucket", "b", "--allow-masked-secrets")

    admin.fail_on = "put_jwt_settings"  # teardown must not write the settings back either
    run("teardown")
    assert admin.settings == other


@pytest.mark.parametrize(
    "first, second",
    [
        (
            ["setup", "--bucket", "b"],
            ["setup", "--bucket", "b", "--existing-issuer", "iss", "--secret-file", "{secret}"],
        ),
        (
            ["setup", "--bucket", "b", "--existing-issuer", "iss", "--secret-file", "{secret}"],
            ["setup", "--bucket", "b"],
        ),
    ],
    ids=["managed-then-existing", "existing-then-managed"],
)
def test_switching_modes_requires_teardown(harness, tmp_path, first, second):
    secret = tmp_path / "secret"
    secret.write_text("s3cret")
    issuer = {"name": "iss", "signingAlgorithm": "HS256", "audiences": ["aud"], "audClaim": "aud", "subClaim": "sub"}
    harness(FakeAdmin(settings={"enabled": True, "issuers": [issuer]}))
    run(*[arg.format(secret=secret) for arg in first])

    with pytest.raises(SystemExit, match="Run teardown before switching modes"):
        run(*[arg.format(secret=secret) for arg in second])


def test_existing_issuer_setup_saves_oauth_flag_before_enabling_it(harness, tmp_path):
    secret = tmp_path / "secret"
    secret.write_text("s3cret")
    issuer = {"name": "iss", "signingAlgorithm": "HS256", "audiences": ["aud"], "audClaim": "aud", "subClaim": "sub"}
    admin = harness(
        FakeAdmin(settings={"enabled": True, "issuers": [issuer]}, oauth=False, fail_on="put_external_user")
    )
    with pytest.raises(SystemExit):
        run("setup", "--bucket", "b", "--existing-issuer", "iss", "--secret-file", str(secret))

    assert jwt_harness.load_state()["oauth_bearer_enabled"] is False
    admin.fail_on = None
    run("teardown")
    assert admin.oauth is False
    assert admin.settings["issuers"] == [issuer]  # a reused issuer is never touched


def http_error(code):
    import io
    import urllib.error

    def urlopen(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, code, "error", {}, io.BytesIO(b'"detail"'))

    return urlopen


def test_deleting_a_missing_external_user_is_not_an_error(monkeypatch):
    admin = jwt_harness.Admin("http://fake:8091", "u", "p")
    monkeypatch.setattr(jwt_harness.urllib.request, "urlopen", http_error(404))
    assert admin.delete_external_user("langgraph-jwt-full") is False

    monkeypatch.setattr(jwt_harness.urllib.request, "urlopen", http_error(500))
    with pytest.raises(SystemExit, match="HTTP 500"):
        admin.delete_external_user("langgraph-jwt-full")
