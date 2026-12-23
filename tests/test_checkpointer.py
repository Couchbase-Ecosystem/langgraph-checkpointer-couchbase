"""Checkpointer integration tests against a live Couchbase cluster.

These tests do not need an LLM. They exercise CouchbaseSaver and
AsyncCouchbaseSaver directly and through a minimal LangGraph StateGraph.

Every test runs for each authentication mode and each way of building the
saver (``from_conn_info`` and ``from_cluster``). Each authentication mode
skips itself when its environment variables are missing:

- always: CB_CLUSTER, CB_BUCKET, CB_SCOPE
- password: CB_USERNAME, CB_PASSWORD
- jwt (Couchbase Server 8.5+): COUCHBASE_JWT_TOKEN (``scripts/jwt_harness.py token --export``
  or a token from your identity provider). Token login needs TLS, so CB_CLUSTER must be
  ``couchbases://...`` (``?tls_verify=none`` for a local self-signed certificate).

The bucket and scope must already exist; the saver creates its collections.
Create the indexes listed in the README so reads see checkpoints written
immediately before.
"""

import itertools
import operator
import os
import uuid
from datetime import timedelta
from typing import Annotated, TypedDict

import pytest
import pytest_asyncio
from acouchbase.cluster import Cluster as ACluster
from couchbase.auth import JwtAuthenticator, PasswordAuthenticator
from couchbase.cluster import Cluster
from couchbase.options import ClusterOptions
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.graph import END, START, StateGraph

from langgraph_checkpointer_couchbase import AsyncCouchbaseSaver, CouchbaseSaver
from langgraph_checkpointer_couchbase import _documents as documents

COMMON_ENV = ["CB_CLUSTER", "CB_BUCKET", "CB_SCOPE"]
AUTH_ENV = {"password": ["CB_USERNAME", "CB_PASSWORD"], "jwt": ["COUCHBASE_JWT_TOKEN"]}
SAVER_PARAMS = [
    pytest.param(combo, id=f"{combo[0]}-{combo[1]}")
    for combo in itertools.product(AUTH_ENV, ["from_conn_info", "from_cluster"])
]


def credentials(auth):
    """``from_conn_info`` credential kwargs for ``auth``; skips the test when they are not configured."""
    missing = [name for name in COMMON_ENV + AUTH_ENV[auth] if not os.getenv(name)]
    if missing:
        pytest.skip(f"{auth} authentication not configured ({', '.join(missing)})")
    if auth == "jwt":
        return {"cb_jwt_token": os.environ["COUCHBASE_JWT_TOKEN"]}
    return {"cb_username": os.environ["CB_USERNAME"], "cb_password": os.environ["CB_PASSWORD"]}


def cluster_options(creds):
    if "cb_jwt_token" in creds:
        return ClusterOptions(JwtAuthenticator(creds["cb_jwt_token"]))
    return ClusterOptions(PasswordAuthenticator(creds["cb_username"], creds["cb_password"]))


def target():
    return dict(bucket_name=os.environ["CB_BUCKET"], scope_name=os.environ["CB_SCOPE"])


@pytest.fixture(params=SAVER_PARAMS)
def saver(request):
    auth, construction = request.param
    creds = credentials(auth)
    if construction == "from_conn_info":
        with CouchbaseSaver.from_conn_info(cb_conn_str=os.environ["CB_CLUSTER"], **creds, **target()) as saver:
            yield saver
        return

    cluster = Cluster(os.environ["CB_CLUSTER"], cluster_options(creds))
    try:
        cluster.wait_until_ready(timedelta(seconds=10))
        with CouchbaseSaver.from_cluster(cluster=cluster, **target()) as saver:
            yield saver
    finally:
        cluster.close()


@pytest_asyncio.fixture(params=SAVER_PARAMS)
async def async_saver(request):
    auth, construction = request.param
    creds = credentials(auth)
    if construction == "from_conn_info":
        async with AsyncCouchbaseSaver.from_conn_info(
            cb_conn_str=os.environ["CB_CLUSTER"], **creds, **target()
        ) as saver:
            yield saver
        return

    cluster = await ACluster.connect(os.environ["CB_CLUSTER"], cluster_options(creds))
    try:
        async with AsyncCouchbaseSaver.from_cluster(cluster=cluster, **target()) as saver:
            yield saver
    finally:
        await cluster.close()


def new_thread_config():
    return {"configurable": {"thread_id": f"test-{uuid.uuid4()}", "checkpoint_ns": ""}}


def make_checkpoint(step):
    checkpoint = empty_checkpoint()
    checkpoint["channel_values"] = {"step": step}
    checkpoint["channel_versions"] = {"step": step}
    return checkpoint


def checkpoint_document_without_metadata(saver, config):
    """A checkpoint document as stored before metadata was always written."""
    checkpoint = make_checkpoint(1)
    key, doc, _ = documents.checkpoint_document(saver.serde, config, checkpoint, {"step": 1})
    del doc["metadata"]
    del doc["metadata_type"]
    return key, doc, checkpoint


class State(TypedDict):
    items: Annotated[list, operator.add]


def build_graph(checkpointer):
    builder = StateGraph(State)
    builder.add_node("first", lambda state: {"items": ["first"]})
    builder.add_node("second", lambda state: {"items": ["second"]})
    builder.add_edge(START, "first")
    builder.add_edge("first", "second")
    builder.add_edge("second", END)
    return builder.compile(checkpointer=checkpointer)


def test_sync_put_get_list_and_writes(saver):
    config = new_thread_config()
    assert saver.get_tuple(config) is None

    first = make_checkpoint(1)
    first_config = saver.put(config, first, {"source": "input", "step": 1}, {})
    second = make_checkpoint(2)
    second_config = saver.put(first_config, second, {"source": "loop", "step": 2}, {})
    saver.put_writes(second_config, [("items", "a"), ("items", "b")], "task-1")

    latest = saver.get_tuple(config)
    assert latest.config["configurable"]["checkpoint_id"] == second["id"]
    assert latest.checkpoint["channel_values"] == {"step": 2}
    assert latest.metadata == {"source": "loop", "step": 2}
    assert latest.parent_config["configurable"]["checkpoint_id"] == first["id"]
    assert sorted(latest.pending_writes) == [("task-1", "items", "a"), ("task-1", "items", "b")]

    by_id = saver.get_tuple(first_config)
    assert by_id.checkpoint["id"] == first["id"]
    assert by_id.parent_config is None

    listed = list(saver.list(config))
    assert [t.checkpoint["id"] for t in listed] == [second["id"], first["id"]]
    assert [t.checkpoint["id"] for t in saver.list(config, limit=1)] == [second["id"]]
    assert [t.checkpoint["id"] for t in saver.list(config, before=second_config)] == [first["id"]]


@pytest.mark.asyncio
async def test_async_put_get_list_and_writes(async_saver):
    saver = async_saver
    config = new_thread_config()
    assert await saver.aget_tuple(config) is None

    first = make_checkpoint(1)
    first_config = await saver.aput(config, first, {"source": "input", "step": 1}, {})
    second = make_checkpoint(2)
    second_config = await saver.aput(first_config, second, {"source": "loop", "step": 2}, {})
    await saver.aput_writes(second_config, [("items", "a")], "task-1")

    latest = await saver.aget_tuple(config)
    assert latest.config["configurable"]["checkpoint_id"] == second["id"]
    assert latest.checkpoint["channel_values"] == {"step": 2}
    assert latest.metadata == {"source": "loop", "step": 2}
    assert latest.parent_config["configurable"]["checkpoint_id"] == first["id"]
    assert latest.pending_writes == [("task-1", "items", "a")]

    listed = [t async for t in saver.alist(config)]
    assert [t.checkpoint["id"] for t in listed] == [second["id"], first["id"]]
    limited = [t async for t in saver.alist(config, limit=1)]
    assert [t.checkpoint["id"] for t in limited] == [second["id"]]


def put_three(put, config):
    """Store three checkpoints with metadata sources input, loop, loop; return their ids, newest first."""
    ids = []
    for step, source in enumerate(["input", "loop", "loop"]):
        checkpoint = make_checkpoint(step)
        config = put(config, checkpoint, {"source": source, "step": step}, {})
        ids.append(checkpoint["id"])
    return list(reversed(ids))


def test_sync_list_filters_on_metadata(saver):
    config = new_thread_config()
    newest, middle, oldest = put_three(saver.put, config)

    assert [t.checkpoint["id"] for t in saver.list(config, filter={"source": "loop"})] == [newest, middle]
    assert [t.checkpoint["id"] for t in saver.list(config, filter={"source": "input"})] == [oldest]
    assert [t.checkpoint["id"] for t in saver.list(config, filter={"source": "loop"}, limit=1)] == [newest]
    assert [t.checkpoint["id"] for t in saver.list(config, filter={"source": "input", "step": 0}, limit=5)] == [oldest]
    assert list(saver.list(config, filter={"source": "update"})) == []


@pytest.mark.asyncio
async def test_async_list_filters_on_metadata(async_saver):
    saver = async_saver
    config = new_thread_config()
    ids = []
    current = config
    for step, source in enumerate(["input", "loop", "loop"]):
        checkpoint = make_checkpoint(step)
        current = await saver.aput(current, checkpoint, {"source": source, "step": step}, {})
        ids.append(checkpoint["id"])
    oldest, middle, newest = ids

    assert [t.checkpoint["id"] async for t in saver.alist(config, filter={"source": "loop"})] == [newest, middle]
    assert [t.checkpoint["id"] async for t in saver.alist(config, filter={"source": "loop"}, limit=1)] == [newest]
    assert [t.checkpoint["id"] async for t in saver.alist(config, filter={"source": "input"})] == [oldest]


def test_sync_delete_thread_removes_every_namespace_and_keeps_other_threads(saver):
    config = new_thread_config()
    child = {"configurable": {**config["configurable"], "checkpoint_ns": "child"}}
    other = new_thread_config()
    stored = saver.put(config, make_checkpoint(1), {"step": 1}, {})
    saver.put_writes(stored, [("items", "a")], "task-1")
    saver.put(child, make_checkpoint(1), {"step": 1}, {})
    saver.put(other, make_checkpoint(1), {"step": 1}, {})

    saver.delete_thread(config["configurable"]["thread_id"])

    assert saver.get_tuple(config) is None
    assert saver.get_tuple(child) is None
    assert list(saver.list(config)) == []
    assert saver.get_tuple(other) is not None
    saver.delete_thread(config["configurable"]["thread_id"])  # deleting again is a no-op


@pytest.mark.asyncio
async def test_async_delete_thread_removes_checkpoints_and_writes(async_saver):
    saver = async_saver
    config = new_thread_config()
    other = new_thread_config()
    stored = await saver.aput(config, make_checkpoint(1), {"step": 1}, {})
    await saver.aput_writes(stored, [("items", "a")], "task-1")
    await saver.aput(other, make_checkpoint(1), {"step": 1}, {})

    await saver.adelete_thread(config["configurable"]["thread_id"])

    assert await saver.aget_tuple(config) is None
    assert await saver.aget_tuple(other) is not None


def put_history(put, config, run_id, steps=3):
    """Store `steps` checkpoints for `run_id` on a thread; return the stored configs, oldest first."""
    stored, current = [], config
    for step in range(steps):
        current = put(current, make_checkpoint(step), {"step": step, "run_id": run_id}, {})
        stored.append(current)
    return stored


def test_sync_copy_prune_and_delete_for_runs(saver):
    source, target = new_thread_config(), new_thread_config()
    run = f"run-{uuid.uuid4()}"
    stored = put_history(saver.put, source, run)
    saver.put_writes(stored[-1], [("items", "a")], "task-1")

    saver.copy_thread(source["configurable"]["thread_id"], target["configurable"]["thread_id"])
    copied = list(saver.list(target))
    assert [t.checkpoint["id"] for t in copied] == [t.checkpoint["id"] for t in saver.list(source)]
    assert copied[0].pending_writes == [("task-1", "items", "a")]

    saver.prune([target["configurable"]["thread_id"]])
    (kept,) = list(saver.list(target))
    assert kept.checkpoint["id"] == copied[0].checkpoint["id"]
    assert kept.pending_writes == [("task-1", "items", "a")]

    # Both threads hold checkpoints of the run: the original and the copy.
    saver.delete_for_runs([run])
    assert saver.get_tuple(source) is None
    assert saver.get_tuple(target) is None


@pytest.mark.asyncio
async def test_async_copy_prune_and_delete_for_runs(async_saver):
    saver = async_saver
    source, target, other = new_thread_config(), new_thread_config(), new_thread_config()
    run = f"run-{uuid.uuid4()}"
    stored, current = [], source
    for step in range(3):
        current = await saver.aput(current, make_checkpoint(step), {"step": step, "run_id": run}, {})
        stored.append(current)
    await saver.aput(other, make_checkpoint(0), {"step": 0, "run_id": f"other-{uuid.uuid4()}"}, {})

    await saver.acopy_thread(source["configurable"]["thread_id"], target["configurable"]["thread_id"])
    assert len([t async for t in saver.alist(target)]) == 3

    await saver.aprune([target["configurable"]["thread_id"]], strategy="keep_latest")
    assert [t.checkpoint["id"] async for t in saver.alist(target)] == [
        (await saver.aget_tuple(source)).checkpoint["id"]
    ]

    await saver.adelete_for_runs([run])
    assert await saver.aget_tuple(source) is None
    assert await saver.aget_tuple(other) is not None


@pytest.mark.asyncio
async def test_async_thread_methods_work_on_a_directly_constructed_saver(async_saver):
    # Constructed without from_conn_info/from_cluster, so create_collections never ran.
    direct = AsyncCouchbaseSaver(async_saver.cluster, **target())
    config, copy = new_thread_config(), new_thread_config()
    await async_saver.aput(config, make_checkpoint(1), {"step": 1, "run_id": "r"}, {})

    await direct.acopy_thread(config["configurable"]["thread_id"], copy["configurable"]["thread_id"])
    await direct.aprune([copy["configurable"]["thread_id"]])
    assert await async_saver.aget_tuple(copy) is not None
    await direct.adelete_thread(config["configurable"]["thread_id"])
    await direct.adelete_thread(copy["configurable"]["thread_id"])
    assert await async_saver.aget_tuple(config) is None
    assert await async_saver.aget_tuple(copy) is None


def test_sync_list_includes_pending_writes(saver):
    config = new_thread_config()
    stored = saver.put(config, make_checkpoint(1), {"step": 1}, {})
    saver.put_writes(stored, [("items", "b")], "task-b", "~pull, 02")
    saver.put_writes(stored, [("items", "a")], "task-a", "~pull, 01")

    (listed,) = list(saver.list(config))
    assert listed.pending_writes == [("task-a", "items", "a"), ("task-b", "items", "b")]


def test_sync_reads_checkpoint_without_metadata(saver):
    config = new_thread_config()
    key, doc, checkpoint = checkpoint_document_without_metadata(saver, config)
    saver.checkpoints_collection.upsert(key, doc)

    fetched = saver.get_tuple(config)
    assert fetched.checkpoint["id"] == checkpoint["id"]
    assert fetched.metadata is None
    assert [t.metadata for t in saver.list(config)] == [None]


@pytest.mark.asyncio
async def test_async_reads_checkpoint_without_metadata(async_saver):
    saver = async_saver
    config = new_thread_config()
    key, doc, checkpoint = checkpoint_document_without_metadata(saver, config)
    await saver.checkpoints_collection.upsert(key, doc)

    fetched = await saver.aget_tuple(config)
    assert fetched.checkpoint["id"] == checkpoint["id"]
    assert fetched.metadata is None
    assert [t.metadata async for t in saver.alist(config)] == [None]


def test_sync_graph_persists_state(saver):
    graph = build_graph(saver)
    config = new_thread_config()

    result = graph.invoke({"items": ["start"]}, config)
    assert result == {"items": ["start", "first", "second"]}

    state = graph.get_state(config)
    assert state.values == {"items": ["start", "first", "second"]}
    assert len(list(graph.get_state_history(config))) >= 3

    # A second run on the same thread continues from the persisted state.
    result = graph.invoke({"items": ["again"]}, config)
    assert result["items"] == ["start", "first", "second", "again", "first", "second"]


@pytest.mark.asyncio
async def test_async_graph_persists_state(async_saver):
    graph = build_graph(async_saver)
    config = new_thread_config()

    result = await graph.ainvoke({"items": ["start"]}, config)
    assert result == {"items": ["start", "first", "second"]}

    state = await graph.aget_state(config)
    assert state.values == {"items": ["start", "first", "second"]}
    history = [s async for s in graph.aget_state_history(config)]
    assert len(history) >= 3
