"""Local JWT test harness for Couchbase Server 8.5+.

Turns a local Couchbase Server into a JWT-accepting cluster so the savers can be
tested with ``JwtAuthenticator``. It registers an HS256 issuer with a random shared
secret, so no identity provider or HTTPS key endpoint is needed; the SDK code path is
the same as for an identity provider's RS256 tokens.

The harness rewrites cluster-wide JWT settings. Use it only on a local cluster you own,
and never commit ``.jwt-harness/`` or the tokens it prints.

    python scripts/jwt_harness.py setup --bucket test
    eval "$(python scripts/jwt_harness.py token --export)"
    python scripts/jwt_harness.py check
    python scripts/jwt_harness.py teardown

Environment:
    COUCHBASE_MGMT_URL           cluster manager URL (default http://localhost:8091)
    COUCHBASE_ADMIN_USERNAME     a Security Admin, e.g. the cluster Administrator
    COUCHBASE_ADMIN_PASSWORD     (CB_USERNAME / CB_PASSWORD are used if these are unset)
    COUCHBASE_JWT_HARNESS_STATE  state file (default .jwt-harness/state.json in the repo)
    CB_CLUSTER, CB_BUCKET, CB_SCOPE, COUCHBASE_JWT_TOKEN   used by ``check``

Only the standard library is needed, except for ``check``, which uses the package.
"""

import argparse
import asyncio
import base64
import hashlib
import hmac
import json
import os
import secrets
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STATE_PATH = REPO_ROOT / ".jwt-harness" / "state.json"
ISSUER_NAME = "langgraph-checkpointer-test-issuer"
AUDIENCE = "langgraph-checkpointer-tests"
DEFAULT_TTL_S = 7200

# External users the tokens map to, by ``sub``. ``app`` has no collection-management
# rights, so the saver must find its collections already created.
PROFILES: dict[str, list[str]] = {
    "full": [
        "bucket_full_access[{bucket}]",
        "query_select[{bucket}]",
        "query_insert[{bucket}]",
        "query_update[{bucket}]",
        "query_delete[{bucket}]",
        "query_manage_index[{bucket}]",
    ],
    "app": [
        "data_reader[{bucket}]",
        "data_writer[{bucket}]",
        "query_select[{bucket}]",
    ],
}


def subject_for(profile: str) -> str:
    """The JWT ``sub`` and external user name for a profile."""
    return f"langgraph-jwt-{profile}"


# --- tokens ---


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def mint_token(
    secret: str,
    subject: str,
    *,
    issuer: str = ISSUER_NAME,
    audience: str = AUDIENCE,
    aud_claim: str = "aud",
    sub_claim: str = "sub",
    ttl_s: int = DEFAULT_TTL_S,
    issued_at: int | None = None,
    extra_claims: dict[str, Any] | None = None,
) -> str:
    """Return an HS256-signed JWT. A negative ``ttl_s`` gives a token that has already expired."""
    now = int(time.time()) if issued_at is None else issued_at
    header = {"alg": "HS256", "typ": "JWT"}
    claims = {
        "iss": issuer,
        sub_claim: subject,
        aud_claim: audience,
        "iat": now,
        "nbf": now - 5,
        "exp": now + ttl_s,
        "jti": secrets.token_hex(8),
    }
    claims.update(extra_claims or {})
    signing_input = ".".join(
        _b64url(json.dumps(part, separators=(",", ":")).encode("utf-8")) for part in (header, claims)
    )
    signature = hmac.new(secret.encode("utf-8"), signing_input.encode("ascii"), hashlib.sha256).digest()
    return f"{signing_input}.{_b64url(signature)}"


def state_token(state: dict[str, Any], subject: str, **kwargs: Any) -> str:
    """Mint a token for ``subject`` from the issuer recorded in the harness state."""
    issuer = state.get("issuer") or {}
    return mint_token(
        state["secret"],
        subject,
        issuer=issuer.get("name", ISSUER_NAME),
        audience=issuer.get("audience", AUDIENCE),
        aud_claim=issuer.get("aud_claim", "aud"),
        sub_claim=issuer.get("sub_claim", "sub"),
        **kwargs,
    )


def token_subject(state: dict[str, Any], token: str) -> str:
    return decode_claims(token)[(state.get("issuer") or {}).get("sub_claim", "sub")]


def decode_claims(token: str) -> dict[str, Any]:
    """A token's claims, without verifying it (for diagnostics)."""
    payload = token.split(".")[1]
    return json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))


# --- state ---


def state_path() -> Path:
    return Path(os.environ.get("COUCHBASE_JWT_HARNESS_STATE") or DEFAULT_STATE_PATH)


def load_state() -> dict[str, Any] | None:
    path = state_path()
    return json.loads(path.read_text()) if path.exists() else None


def save_state(state: dict[str, Any]) -> None:
    path = state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2))
    path.chmod(0o600)


def require_state() -> dict[str, Any]:
    state = load_state()
    if state is None:
        raise SystemExit(f"error: no harness state at {state_path()}. Run `setup` first.")
    return state


# --- cluster manager REST API ---


NOT_FOUND = object()  # what Admin.request returns for a 404 when called with ok_404=True


class Admin:
    """Minimal client for the cluster manager REST API (port 8091)."""

    def __init__(self, base_url: str, username: str, password: str) -> None:
        self.base_url = base_url.rstrip("/")
        credentials = base64.b64encode(f"{username}:{password}".encode()).decode()
        self._auth_header = f"Basic {credentials}"

    @classmethod
    def from_env(cls) -> "Admin":
        username = os.environ.get("COUCHBASE_ADMIN_USERNAME") or os.environ.get("CB_USERNAME")
        password = os.environ.get("COUCHBASE_ADMIN_PASSWORD") or os.environ.get("CB_PASSWORD")
        if not username or not password:
            raise SystemExit(
                "error: set COUCHBASE_ADMIN_USERNAME and COUCHBASE_ADMIN_PASSWORD "
                "(a Security Admin, e.g. the cluster Administrator)."
            )
        return cls(os.environ.get("COUCHBASE_MGMT_URL") or "http://localhost:8091", username, password)

    def request(
        self, method: str, path: str, *, json_body: Any = None, form: dict[str, str] | None = None, ok_404: bool = False
    ):
        headers = {"Authorization": self._auth_header}
        data = None
        if json_body is not None:
            data = json.dumps(json_body).encode()
            headers["Content-Type"] = "application/json"
        elif form is not None:
            data = urllib.parse.urlencode(form).encode()
            headers["Content-Type"] = "application/x-www-form-urlencoded"
        req = urllib.request.Request(self.base_url + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                body = response.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as error:
            if ok_404 and error.code == 404:
                return NOT_FOUND
            detail = error.read().decode("utf-8", "replace").strip()
            raise SystemExit(f"error: {method} {path} -> HTTP {error.code}: {detail}") from None
        try:
            return json.loads(body) if body else None
        except json.JSONDecodeError:
            return body

    def server_version(self) -> str:
        return (self.request("GET", "/pools") or {}).get("implementationVersion", "unknown")

    def get_jwt_settings(self) -> dict[str, Any]:
        return self.request("GET", "/settings/jwt") or {}

    def put_jwt_settings(self, settings: dict[str, Any]) -> None:
        self.request("PUT", "/settings/jwt", json_body=settings)

    def delete_jwt_settings(self) -> None:
        self.request("DELETE", "/settings/jwt")

    def oauth_bearer_enabled(self) -> bool:
        return bool((self.request("GET", "/settings/security") or {}).get("oauthBearerEnabled"))

    def set_oauth_bearer_enabled(self, enabled: bool) -> None:
        self.request("POST", "/settings/security", form={"oauthBearerEnabled": str(enabled).lower()})

    def put_external_user(self, name: str, roles: list[str]) -> None:
        path = "/settings/rbac/users/external/" + urllib.parse.quote(name)
        self.request("PUT", path, form={"name": name, "roles": ",".join(roles)})

    def delete_external_user(self, name: str) -> bool:
        """Delete an external user; False if it was already gone (for example a retried teardown)."""
        path = "/settings/rbac/users/external/" + urllib.parse.quote(name)
        return self.request("DELETE", path, ok_404=True) is not NOT_FOUND


def build_issuer(secret: str) -> dict[str, Any]:
    """The issuer definition the harness registers with the cluster."""
    return {
        "name": ISSUER_NAME,
        "signingAlgorithm": "HS256",
        "sharedSecret": secret,
        "audClaim": "aud",
        "audienceHandling": "any",
        "audiences": [AUDIENCE],
        "subClaim": "sub",
        "jitProvisioning": False,
        "subMaps": [],
        "groupsMaps": [],
        "rolesMaps": [],
    }


def other_issuers(settings: dict[str, Any]) -> list[dict[str, Any]]:
    return [issuer for issuer in settings.get("issuers") or [] if issuer.get("name") != ISSUER_NAME]


# --- commands ---


def cmd_setup(args: argparse.Namespace) -> int:
    admin = Admin.from_env()
    print(f"Couchbase Server {admin.server_version()} at {admin.base_url}")

    previous = load_state()
    if previous and (previous.get("issuer") or {}).get("managed", True) == bool(args.existing_issuer):
        mode = "--existing-issuer" if not (previous.get("issuer") or {}).get("managed", True) else "managed-issuer"
        raise SystemExit(f"error: {state_path()} is from a {mode} setup. Run teardown before switching modes.")
    current = admin.get_jwt_settings()
    oauth_bearer_was = previous["oauth_bearer_enabled"] if previous else admin.oauth_bearer_enabled()
    if args.existing_issuer:
        return setup_existing_issuer(args, admin, current, oauth_bearer_was)

    masked = [
        issuer["name"] for issuer in other_issuers(current) if set(str(issuer.get("sharedSecret") or "")) == {"*"}
    ]
    if masked and not args.allow_masked_secrets:
        raise SystemExit(
            f"error: issuer(s) {', '.join(masked)} already exist with a masked sharedSecret. Writing the JWT "
            "settings back may replace that secret with the mask. Re-enter those secrets afterwards, or rerun "
            "with --allow-masked-secrets if the server keeps masked secrets unchanged."
        )
    # Keep the settings from before the first setup, so teardown restores them.
    original = previous["original_settings"] if previous else current
    if previous and previous.get("secret") and not args.rotate_secret:
        secret = previous["secret"]
    else:
        secret = secrets.token_hex(32)

    # Recovery state goes to disk before anything on the cluster changes, so teardown can undo
    # a setup that fails part way.
    save_state(
        {
            "secret": secret,
            "issuer": {
                "name": ISSUER_NAME,
                "audience": AUDIENCE,
                "aud_claim": "aud",
                "sub_claim": "sub",
                "managed": True,
            },
            "bucket": args.bucket,
            "original_settings": original,
            "oauth_bearer_enabled": oauth_bearer_was,
            "users": planned_users(),
        }
    )
    enable_oauth_bearer(admin)
    settings = dict(current)
    settings["enabled"] = True
    settings["issuers"] = other_issuers(current) + [build_issuer(secret)]
    admin.put_jwt_settings(settings)
    print(f"Registered JWT issuer '{ISSUER_NAME}' (HS256, aud={AUDIENCE}).")
    create_users(admin, args.bucket)
    print_next_steps()
    return 0


def setup_existing_issuer(args, admin, current, oauth_bearer_was) -> int:
    """Reuse an HS256 issuer already configured on the cluster; its JWT settings are left as they are."""
    issuer = next((i for i in current.get("issuers") or [] if i.get("name") == args.existing_issuer), None)
    if issuer is None:
        names = ", ".join(i.get("name", "?") for i in current.get("issuers") or []) or "none"
        raise SystemExit(f"error: no issuer named {args.existing_issuer!r} on the cluster (found: {names}).")
    if issuer.get("signingAlgorithm") != "HS256":
        raise SystemExit(
            f"error: issuer {args.existing_issuer!r} uses {issuer.get('signingAlgorithm')}; only HS256 can be reused."
        )
    if issuer.get("subMaps") or issuer.get("jitProvisioning"):
        print("note: the issuer has subMaps or JIT provisioning; tokens may map to other users than the harness's.")
    if not current.get("enabled", True):
        raise SystemExit("error: JWT authentication is disabled on the cluster.")

    secret = read_secret(args.secret_file)
    # Recovery state goes to disk before anything on the cluster changes (see cmd_setup).
    save_state(
        {
            "secret": secret,
            "issuer": {
                "name": issuer["name"],
                "audience": (issuer.get("audiences") or [""])[0],
                "aud_claim": issuer.get("audClaim") or "aud",
                "sub_claim": issuer.get("subClaim") or "sub",
                "managed": False,
            },
            "bucket": args.bucket,
            "oauth_bearer_enabled": oauth_bearer_was,
            "users": planned_users(),
        }
    )
    enable_oauth_bearer(admin)
    create_users(admin, args.bucket)
    print(f"Reusing issuer '{issuer['name']}' (HS256); the cluster's JWT settings were not changed.")
    print_next_steps()
    return 0


def read_secret(secret_file: str | None) -> str:
    if secret_file:
        secret = Path(secret_file).read_text().strip()
    else:
        secret = os.environ.get("COUCHBASE_JWT_SHARED_SECRET", "")
    if not secret:
        raise SystemExit(
            "error: give the issuer's shared secret with --secret-file PATH or COUCHBASE_JWT_SHARED_SECRET."
        )
    return secret


def enable_oauth_bearer(admin: "Admin") -> None:
    if not admin.oauth_bearer_enabled():
        admin.set_oauth_bearer_enabled(True)
        print("Enabled oauthBearerEnabled (needed for SDK KV connections with a JWT).")


def planned_users() -> list[str]:
    return [subject_for(profile) for profile in PROFILES]


def create_users(admin: "Admin", bucket: str) -> list[str]:
    users = []
    for profile, templates in PROFILES.items():
        name = subject_for(profile)
        roles = [template.format(bucket=bucket) for template in templates]
        admin.put_external_user(name, roles)
        users.append(name)
        print(f"External user '{name}' ({profile}): {', '.join(roles)}")
    return users


def print_next_steps() -> None:
    print(f"State written to {state_path()}")
    print("\nNext:")
    print('  eval "$(python scripts/jwt_harness.py token --export)"')
    print("  python scripts/jwt_harness.py check")


def cmd_token(args: argparse.Namespace) -> int:
    state = require_state()
    extra: dict[str, Any] = {}
    for item in args.claim or []:
        name, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"error: --claim expects NAME=VALUE, got {item!r}")
        try:
            extra[name] = json.loads(value)
        except json.JSONDecodeError:
            extra[name] = value
    token = state_token(state, args.sub or subject_for(args.profile), ttl_s=args.ttl, extra_claims=extra)
    print(f"export COUCHBASE_JWT_TOKEN={token}" if args.export else token)
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    from datetime import timedelta

    from couchbase.auth import JwtAuthenticator
    from couchbase.cluster import Cluster
    from couchbase.options import ClusterOptions
    from langgraph.checkpoint.base import empty_checkpoint

    sys.path.insert(0, str(REPO_ROOT))
    from langgraph_checkpointer_couchbase import AsyncCouchbaseSaver, CouchbaseSaver

    state = require_state()
    token = os.environ.get("COUCHBASE_JWT_TOKEN") or state_token(state, subject_for("full"))
    subject = token_subject(state, token)
    print(f"Token sub={subject} exp in {decode_claims(token)['exp'] - int(time.time())}s")

    # Token login over KV needs TLS; tls_verify=none suits a local self-signed certificate only.
    conn_str = os.environ.get("CB_CLUSTER") or "couchbases://localhost?tls_verify=none"
    target = dict(
        bucket_name=os.environ.get("CB_BUCKET") or state["bucket"],
        scope_name=os.environ.get("CB_SCOPE") or "langgraph",
    )
    failures = 0

    def step(name, fn):
        nonlocal failures
        try:
            result = fn()
        except Exception as error:  # noqa: BLE001 - report every failure and keep going
            failures += 1
            print(f"  FAIL {name}: {type(error).__name__}: {error}")
            return None
        print(f"  ok   {name}")
        return result

    def put_and_list(saver):
        config = {"configurable": {"thread_id": f"jwt-harness-{uuid.uuid4()}", "checkpoint_ns": ""}}
        saver.put(config, empty_checkpoint(), {"source": "jwt-harness"}, {})
        assert len(list(saver.list(config))) == 1, "checkpoint not listed"

    async def aput_and_alist(saver):
        config = {"configurable": {"thread_id": f"jwt-harness-{uuid.uuid4()}", "checkpoint_ns": ""}}
        await saver.aput(config, empty_checkpoint(), {"source": "jwt-harness"}, {})
        assert len([t async for t in saver.alist(config)]) == 1, "checkpoint not listed"

    print("sync:")
    cluster = step("connect", lambda: Cluster(conn_str, ClusterOptions(JwtAuthenticator(token))))
    if cluster:
        step("wait_until_ready", lambda: cluster.wait_until_ready(timedelta(seconds=10)))
        cluster.close()
    try:
        with CouchbaseSaver.from_conn_info(cb_conn_str=conn_str, cb_jwt_token=token, **target) as saver:
            print("  ok   build saver")
            step("put + list", lambda: put_and_list(saver))
            step("update_jwt_token", lambda: saver.update_jwt_token(state_token(state, subject)))
            step("put + list after rotation", lambda: put_and_list(saver))
    except Exception as error:  # noqa: BLE001
        failures += 1
        print(f"  FAIL build saver: {type(error).__name__}: {error}")

    print("async:")

    async def run_async():
        nonlocal failures
        try:
            async with AsyncCouchbaseSaver.from_conn_info(cb_conn_str=conn_str, cb_jwt_token=token, **target) as saver:
                print("  ok   build saver")
                for name, action in (
                    ("aput + alist", lambda: aput_and_alist(saver)),
                    ("update_jwt_token", None),
                    ("aput + alist after rotation", lambda: aput_and_alist(saver)),
                ):
                    try:
                        if action is None:
                            saver.update_jwt_token(state_token(state, subject))
                        else:
                            await action()
                        print(f"  ok   {name}")
                    except Exception as error:  # noqa: BLE001
                        failures += 1
                        print(f"  FAIL {name}: {type(error).__name__}: {error}")
        except Exception as error:  # noqa: BLE001
            failures += 1
            print(f"  FAIL build saver: {type(error).__name__}: {error}")

    asyncio.run(run_async())
    print("PASS" if not failures else f"{failures} step(s) failed")
    return 1 if failures else 0


def cmd_status(args: argparse.Namespace) -> int:
    admin = Admin.from_env()
    settings = admin.get_jwt_settings()
    for issuer in settings.get("issuers") or []:
        if issuer.get("sharedSecret"):
            issuer["sharedSecret"] = "***"
    print(f"Couchbase Server {admin.server_version()} at {admin.base_url}")
    print("JWT settings:")
    print(json.dumps(settings, indent=2))
    state = load_state()
    if state:
        state = {**state, "secret": "***"}
    print(f"Harness state: {json.dumps(state, indent=2) if state else 'none'} ({state_path()})")
    return 0


def cmd_teardown(args: argparse.Namespace) -> int:
    admin = Admin.from_env()
    state = load_state()
    users = state["users"] if state else planned_users()
    for name in users:
        removed = admin.delete_external_user(name)
        print(f"Removed external user '{name}'" if removed else f"External user '{name}' was already gone")

    if state and not (state.get("issuer") or {}).get("managed", True):
        # Reused an existing issuer: the cluster's JWT settings were never changed.
        finish_teardown(admin, state)
        return 0

    original = (state or {}).get("original_settings") or {}
    current = admin.get_jwt_settings()
    remaining = other_issuers(current)
    if len(remaining) == len(current.get("issuers") or []):
        # The harness issuer isn't registered (setup failed before registering it, or a retried
        # teardown already removed it): leave the JWT settings alone.
        print(f"Issuer '{ISSUER_NAME}' is not registered; JWT settings left unchanged.")
    elif remaining:
        settings = dict(current)
        settings["issuers"] = remaining
        if "enabled" in original:
            settings["enabled"] = original["enabled"]
        admin.put_jwt_settings(settings)
        print(f"Removed issuer '{ISSUER_NAME}'; kept {len(remaining)} other(s).")
        masked = [i["name"] for i in remaining if set(str(i.get("sharedSecret") or "")) == {"*"}]
        if masked:
            print(f"Check the shared secret of {', '.join(masked)}: it was written back masked.")
    else:
        admin.delete_jwt_settings()
        print("Reset JWT settings (the harness issuer was the only one).")

    finish_teardown(admin, state)
    return 0


def finish_teardown(admin: "Admin", state: dict[str, Any] | None) -> None:
    if state and state.get("oauth_bearer_enabled") is False:
        admin.set_oauth_bearer_enabled(False)
        print("Restored oauthBearerEnabled=false.")
    if state_path().exists():
        state_path().unlink()
        print(f"Deleted {state_path()}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python scripts/jwt_harness.py", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    setup = commands.add_parser("setup", help="register the issuer and test users")
    setup.add_argument("--bucket", default=os.environ.get("CB_BUCKET") or "test")
    setup.add_argument("--rotate-secret", action="store_true", help="replace the signing secret")
    setup.add_argument(
        "--existing-issuer",
        metavar="NAME",
        help="reuse this HS256 issuer already on the cluster instead of registering one; JWT settings are not changed",
    )
    setup.add_argument(
        "--secret-file",
        metavar="PATH",
        help="file holding the existing issuer's shared secret (default: $COUCHBASE_JWT_SHARED_SECRET)",
    )
    setup.add_argument(
        "--allow-masked-secrets",
        action="store_true",
        help="write the JWT settings even though other issuers' shared secrets are masked",
    )
    setup.set_defaults(func=cmd_setup)

    token = commands.add_parser("token", help="mint a token")
    token.add_argument("--profile", choices=sorted(PROFILES), default="full")
    token.add_argument(
        "--ttl", type=int, default=DEFAULT_TTL_S, metavar="SECONDS", help="negative for an expired token"
    )
    token.add_argument("--sub", help="token subject (default: the profile's harness user)")
    token.add_argument("--claim", action="append", metavar="NAME=VALUE", help="extra claim; VALUE is JSON if it parses")
    token.add_argument("--export", action="store_true", help="print as a shell export line")
    token.set_defaults(func=cmd_token)

    check = commands.add_parser("check", help="smoke-test the savers with a JWT ($COUCHBASE_JWT_TOKEN if set)")
    check.set_defaults(func=cmd_check)

    status = commands.add_parser("status", help="show cluster JWT settings and harness state")
    status.set_defaults(func=cmd_status)

    teardown = commands.add_parser("teardown", help="undo setup")
    teardown.set_defaults(func=cmd_teardown)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
