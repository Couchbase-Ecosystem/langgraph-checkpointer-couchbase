"""JWT tests against a local Couchbase Server 8.5+ set up by ``scripts/jwt_harness.py``.

Not run in CI (no 8.5 image is published yet). To run:

    python scripts/jwt_harness.py setup --bucket "$CB_BUCKET"
    eval "$(python scripts/jwt_harness.py token --export)"
    pytest tests/test_jwt.py -v

Needs CB_CLUSTER, CB_BUCKET, CB_SCOPE, COUCHBASE_JWT_TOKEN and the harness state file,
which the tests use to mint fresh, expired and data-only tokens. Token login needs TLS:
CB_CLUSTER must be ``couchbases://...`` (``?tls_verify=none`` for a local self-signed certificate).
"""

import os
import sys
import uuid
from pathlib import Path

import pytest
from couchbase.exceptions import AuthenticationException, RequestCanceledException
from langgraph.checkpoint.base import empty_checkpoint

from langgraph_checkpointer_couchbase import AsyncCouchbaseSaver, CouchbaseSaver, MissingCollectionsError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import jwt_harness  # noqa: E402

REQUIRED_ENV = ["CB_CLUSTER", "CB_BUCKET", "CB_SCOPE", "COUCHBASE_JWT_TOKEN"]
STATE = jwt_harness.load_state()

pytestmark = pytest.mark.skipif(
    any(not os.getenv(name) for name in REQUIRED_ENV) or STATE is None,
    reason=f"JWT harness not configured ({', '.join(REQUIRED_ENV)} and `jwt_harness.py setup`)",
)


def token(profile="full", **kwargs):
    return jwt_harness.state_token(STATE, jwt_harness.subject_for(profile), **kwargs)


def conn(**overrides):
    return dict(
        cb_conn_str=os.environ["CB_CLUSTER"],
        bucket_name=os.environ["CB_BUCKET"],
        scope_name=os.environ["CB_SCOPE"],
        **overrides,
    )


def new_thread_config():
    return {"configurable": {"thread_id": f"jwt-{uuid.uuid4()}", "checkpoint_ns": ""}}


def put_and_list(saver):
    config = new_thread_config()
    checkpoint = empty_checkpoint()
    saver.put(config, checkpoint, {"step": 1}, {})
    assert [t.checkpoint["id"] for t in saver.list(config)] == [checkpoint["id"]]


async def aput_and_alist(saver):
    config = new_thread_config()
    checkpoint = empty_checkpoint()
    await saver.aput(config, checkpoint, {"step": 1}, {})
    assert [t.checkpoint["id"] async for t in saver.alist(config)] == [checkpoint["id"]]


def test_sync_rotation_keeps_kv_and_query_working():
    with CouchbaseSaver.from_conn_info(**conn(cb_jwt_token=token(ttl_s=60))) as saver:
        put_and_list(saver)
        saver.update_jwt_token(token())
        put_and_list(saver)


@pytest.mark.asyncio
async def test_async_rotation_keeps_kv_and_query_working():
    async with AsyncCouchbaseSaver.from_conn_info(**conn(cb_jwt_token=token(ttl_s=60))) as saver:
        await aput_and_alist(saver)
        saver.update_jwt_token(token())
        await aput_and_alist(saver)


def test_data_only_user_uses_existing_collections():
    # Make sure the collections exist, then connect as a user that cannot create them.
    with CouchbaseSaver.from_conn_info(**conn(cb_jwt_token=token())):
        pass
    with CouchbaseSaver.from_conn_info(**conn(cb_jwt_token=token("app"))) as saver:
        put_and_list(saver)


@pytest.mark.asyncio
async def test_async_data_only_user_uses_existing_collections():
    async with AsyncCouchbaseSaver.from_conn_info(**conn(cb_jwt_token=token())):
        pass
    async with AsyncCouchbaseSaver.from_conn_info(**conn(cb_jwt_token=token("app"))) as saver:
        await aput_and_alist(saver)


@pytest.mark.parametrize(
    "bad_token",
    [
        pytest.param(lambda: token(ttl_s=-120), id="expired"),
        pytest.param(
            lambda: jwt_harness.state_token({**STATE, "secret": "wrong"}, "langgraph-jwt-full"), id="bad-signature"
        ),
    ],
)
def test_rejected_token_raises_authentication_exception_at_connect(bad_token):
    with pytest.raises(AuthenticationException):
        with CouchbaseSaver.from_conn_info(**conn(cb_jwt_token=bad_token())):
            pass


def test_rotating_to_rejected_token_fails_operations_until_rotated_back():
    with CouchbaseSaver.from_conn_info(**conn(cb_jwt_token=token())) as saver:
        saver.update_jwt_token(token(ttl_s=-120))
        with pytest.raises(RequestCanceledException):
            saver.put(new_thread_config(), empty_checkpoint(), {}, {})
        with pytest.raises(AuthenticationException):
            list(saver.list(new_thread_config()))
        saver.update_jwt_token(token())
        put_and_list(saver)


def test_data_only_user_gets_clear_error_for_missing_collections():
    missing = f"missing_{uuid.uuid4().hex[:8]}"
    with pytest.raises(MissingCollectionsError, match=missing):
        with CouchbaseSaver.from_conn_info(**conn(cb_jwt_token=token("app"), checkpoints_collection_name=missing)):
            pass


@pytest.mark.asyncio
async def test_async_data_only_user_gets_clear_error_for_missing_collections():
    missing = f"missing_{uuid.uuid4().hex[:8]}"
    with pytest.raises(MissingCollectionsError, match=missing):
        async with AsyncCouchbaseSaver.from_conn_info(
            **conn(cb_jwt_token=token("app"), checkpoint_writes_collection_name=missing)
        ):
            pass
