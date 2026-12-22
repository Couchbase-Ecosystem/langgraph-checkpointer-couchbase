"""LangGraph's checkpointer conformance suite against a live Couchbase cluster.

``langgraph-checkpoint-conformance`` tests a saver against LangGraph's own definition of a
checkpointer. It drives the async API, so it runs against ``AsyncCouchbaseSaver``.

Needs CB_CLUSTER, CB_USERNAME, CB_PASSWORD, CB_BUCKET, CB_SCOPE for a user that can create
collections and indexes (CI uses the cluster Administrator), and
``pip install langgraph-checkpoint-conformance``. That package needs langgraph-checkpoint 4.4+,
so the CI job that tests the dependency floors skips this file.

Some conformance tests list checkpoints across all threads, so each capability gets a fresh
pair of collections, with the recommended indexes, which is dropped afterwards.
"""
import os
import time
import uuid
from datetime import timedelta

import pytest

conformance = pytest.importorskip("langgraph.checkpoint.conformance")

from couchbase.auth import PasswordAuthenticator  # noqa: E402
from couchbase.cluster import Cluster  # noqa: E402
from couchbase.exceptions import KeyspaceNotFoundException  # noqa: E402
from couchbase.options import ClusterOptions  # noqa: E402

from langgraph_checkpointer_couchbase import AsyncCouchbaseSaver  # noqa: E402
from langgraph_checkpointer_couchbase import _documents as documents  # noqa: E402

REQUIRED_ENV = ["CB_CLUSTER", "CB_USERNAME", "CB_PASSWORD", "CB_BUCKET", "CB_SCOPE"]

pytestmark = pytest.mark.skipif(
    any(not os.getenv(name) for name in REQUIRED_ENV),
    reason=f"Couchbase connection not configured ({', '.join(REQUIRED_ENV)})",
)


def admin_cluster():
    cluster = Cluster(
        os.environ["CB_CLUSTER"],
        ClusterOptions(PasswordAuthenticator(os.environ["CB_USERNAME"], os.environ["CB_PASSWORD"])),
    )
    cluster.wait_until_ready(timedelta(seconds=10))
    return cluster


def create_collections(names):
    bucket, scope = os.environ["CB_BUCKET"], os.environ["CB_SCOPE"]
    cluster = admin_cluster()
    try:
        manager = cluster.bucket(bucket).collections()
        for name in names:
            manager.create_collection(scope, name)
        for name in names:
            keyspace = documents.collection_keyspace(bucket, scope, name)
            statement = f"CREATE INDEX `idx_{name}` ON {keyspace}(thread_id, checkpoint_ns, checkpoint_id)"
            # A new collection takes a moment to become visible to the Query Service.
            for _ in range(30):
                try:
                    cluster.query(statement).execute()
                    break
                except KeyspaceNotFoundException:
                    time.sleep(1)
            else:
                raise RuntimeError(f"collection {name} never became visible to the Query Service")
    finally:
        cluster.close()


def drop_collections(names):
    cluster = admin_cluster()
    try:
        manager = cluster.bucket(os.environ["CB_BUCKET"]).collections()
        for name in names:
            manager.drop_collection(os.environ["CB_SCOPE"], name)
    finally:
        cluster.close()


@conformance.checkpointer_test(name="AsyncCouchbaseSaver")
async def couchbase_checkpointer():
    tag = uuid.uuid4().hex[:8]
    names = [f"conformance_{tag}_checkpoints", f"conformance_{tag}_writes"]
    create_collections(names)
    try:
        async with AsyncCouchbaseSaver.from_conn_info(
            cb_conn_str=os.environ["CB_CLUSTER"],
            cb_username=os.environ["CB_USERNAME"],
            cb_password=os.environ["CB_PASSWORD"],
            bucket_name=os.environ["CB_BUCKET"],
            scope_name=os.environ["CB_SCOPE"],
            checkpoints_collection_name=names[0],
            checkpoint_writes_collection_name=names[1],
        ) as saver:
            yield saver
    finally:
        drop_collections(names)


@pytest.mark.asyncio
async def test_async_saver_passes_langgraph_conformance():
    report = await conformance.validate(couchbase_checkpointer)
    report.print_report()

    failures = {
        capability: result.failures
        for capability, result in report.results.items()
        if result.passed is False
    }
    assert not failures, f"conformance failures: {failures}"
    assert report.passed_all_base(), "the base capabilities (put, put_writes, get_tuple, list) must all pass"
