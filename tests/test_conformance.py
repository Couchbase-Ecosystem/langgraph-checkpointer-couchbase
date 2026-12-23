"""LangGraph's checkpointer conformance suite against a live Couchbase cluster.

``langgraph-checkpoint-conformance`` tests a saver against LangGraph's own definition of a
checkpointer. It drives the async API: ``AsyncCouchbaseSaver`` runs as is, and ``CouchbaseSaver``
runs through a test-only adapter that exposes its sync methods under the async names.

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
from contextlib import contextmanager
from datetime import timedelta

import pytest

conformance = pytest.importorskip("langgraph.checkpoint.conformance")

from couchbase.auth import PasswordAuthenticator  # noqa: E402
from couchbase.cluster import Cluster  # noqa: E402
from couchbase.exceptions import CollectionNotFoundException, KeyspaceNotFoundException  # noqa: E402
from couchbase.options import ClusterOptions  # noqa: E402

from langgraph.checkpoint.base import BaseCheckpointSaver  # noqa: E402

from langgraph_checkpointer_couchbase import AsyncCouchbaseSaver, CouchbaseSaver  # noqa: E402
from langgraph_checkpointer_couchbase import _documents as documents  # noqa: E402

REQUIRED_ENV = ["CB_CLUSTER", "CB_USERNAME", "CB_PASSWORD", "CB_BUCKET", "CB_SCOPE"]

# Every capability both savers implement. delta_channel_history and transcript (LangGraph's beta
# DeltaChannel and TranscriptChannel) are not implemented.
SUPPORTED = {"put", "put_writes", "get_tuple", "list", "delete_thread", "delete_for_runs", "copy_thread", "prune"}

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
            try:
                manager.drop_collection(os.environ["CB_SCOPE"], name)  # drops its indexes too
            except CollectionNotFoundException:
                pass  # setup failed before creating it
    finally:
        cluster.close()


@contextmanager
def fresh_collections():
    tag = uuid.uuid4().hex[:8]
    names = [f"conformance_{tag}_checkpoints", f"conformance_{tag}_writes"]
    try:
        create_collections(names)  # inside the try: a failed setup still drops what it created
        yield names
    finally:
        drop_collections(names)


def conn_info(names):
    return dict(
        cb_conn_str=os.environ["CB_CLUSTER"],
        cb_username=os.environ["CB_USERNAME"],
        cb_password=os.environ["CB_PASSWORD"],
        bucket_name=os.environ["CB_BUCKET"],
        scope_name=os.environ["CB_SCOPE"],
        checkpoints_collection_name=names[0],
        checkpoint_writes_collection_name=names[1],
    )


class SyncSaverAsAsync(BaseCheckpointSaver):
    """Runs ``CouchbaseSaver``'s sync methods under the async names the suite calls."""

    def __init__(self, saver: CouchbaseSaver) -> None:
        super().__init__(serde=saver.serde)
        self.saver = saver

    async def aget_tuple(self, config):
        return self.saver.get_tuple(config)

    async def alist(self, config, *, filter=None, before=None, limit=None):
        for checkpoint_tuple in self.saver.list(config, filter=filter, before=before, limit=limit):
            yield checkpoint_tuple

    async def aput(self, config, checkpoint, metadata, new_versions):
        return self.saver.put(config, checkpoint, metadata, new_versions)

    async def aput_writes(self, config, writes, task_id, task_path=""):
        self.saver.put_writes(config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id):
        self.saver.delete_thread(thread_id)

    async def adelete_for_runs(self, run_ids):
        self.saver.delete_for_runs(run_ids)

    async def acopy_thread(self, source_thread_id, target_thread_id):
        self.saver.copy_thread(source_thread_id, target_thread_id)

    async def aprune(self, thread_ids, *, strategy="keep_latest"):
        self.saver.prune(thread_ids, strategy=strategy)


@conformance.checkpointer_test(name="AsyncCouchbaseSaver")
async def async_checkpointer():
    with fresh_collections() as names:
        async with AsyncCouchbaseSaver.from_conn_info(**conn_info(names)) as saver:
            yield saver


@conformance.checkpointer_test(name="CouchbaseSaver")
async def sync_checkpointer():
    with fresh_collections() as names:
        with CouchbaseSaver.from_conn_info(**conn_info(names)) as saver:
            yield SyncSaverAsAsync(saver)


@pytest.mark.asyncio
@pytest.mark.parametrize("registered", [async_checkpointer, sync_checkpointer], ids=["async", "sync"])
async def test_saver_passes_langgraph_conformance(registered):
    # Only the supported capabilities: each one costs a fresh pair of collections.
    report = await conformance.validate(registered, capabilities=SUPPORTED)
    report.print_report()

    failures = {
        capability: result.failures
        for capability, result in report.results.items()
        if result.passed is False
    }
    assert not failures, f"conformance failures: {failures}"
    detected = {capability for capability, result in report.results.items() if result.detected}
    assert detected == SUPPORTED, f"capabilities not detected: {SUPPORTED - detected}"
    assert report.passed_all_base()
