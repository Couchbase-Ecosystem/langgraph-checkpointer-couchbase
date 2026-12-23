"""Couchbase document and query layout shared by the sync and async savers.

``CouchbaseSaver`` and ``AsyncCouchbaseSaver`` differ only in how they talk to
Couchbase. Everything else lives here: the document keys, the document shape,
the SQL++ statements, and turning query rows back into ``CheckpointTuple``
values. Keeping it in one place stops the two savers from drifting apart, and
lets the layout be tested without a cluster.
"""

import logging
from collections.abc import AsyncIterable, AsyncIterator, Iterable, Iterator, Sequence
from typing import Any, cast

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    writes_sort_key,
)
from langgraph.checkpoint.serde.base import SerializerProtocol

from .utils import _decode_binary, _encode_binary

logger = logging.getLogger(__name__)

# Serialization type assumed for metadata written before ``metadata_type`` was stored.
DEFAULT_METADATA_TYPE = "json"

Query = tuple[str, list[Any]]
PendingWrite = tuple[str, str, Any]


def collection_keyspace(bucket_name: str, scope_name: str, collection_name: str) -> str:
    """The SQL++ keyspace for a collection, as the query builders below take it."""
    return f"`{bucket_name}`.`{scope_name}`.`{collection_name}`"


def _key(*parts: Any) -> str:
    """Document key: the parts joined with ``::``."""
    return "::".join(str(part) for part in parts)


def get_checkpoint_query(config: RunnableConfig, keyspace: str) -> Query:
    """Query for the checkpoint named by ``config``, or the thread's latest one."""
    thread_id = config["configurable"]["thread_id"]
    checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
    checkpoint_id = get_checkpoint_id(config)

    query = f"SELECT * FROM {keyspace} WHERE thread_id = $1 AND checkpoint_ns = $2"
    params: list[Any] = [thread_id, checkpoint_ns]
    if checkpoint_id:
        query += " AND checkpoint_id = $3"
        params.append(checkpoint_id)
    query += " ORDER BY checkpoint_id DESC LIMIT 1"
    return query, params


def pending_writes_query(checkpoint_doc: dict[str, Any], keyspace: str) -> Query:
    """Query for the writes stored against a checkpoint document."""
    query = f"SELECT * FROM {keyspace} WHERE thread_id = $1 AND checkpoint_ns = $2 AND checkpoint_id = $3"
    params = [
        checkpoint_doc["thread_id"],
        checkpoint_doc["checkpoint_ns"],
        checkpoint_doc["checkpoint_id"] or "",
    ]
    return query, params


def thread_document_ids_query(thread_id: str, keyspace: str) -> Query:
    """Query for the keys of every document of a thread, in all namespaces.

    ``delete_thread`` removes them with KV operations, which need only ``data_writer``;
    a SQL++ ``DELETE`` would need ``query_delete`` too.
    """
    return f"SELECT RAW META().id FROM {keyspace} WHERE thread_id = $1", [str(thread_id)]


PRUNE_STRATEGIES = ("keep_latest", "delete")


def thread_ids_argument(thread_ids: Sequence[str], name: str) -> list[str]:
    """``thread_ids``/``run_ids`` as strings; a bare string is refused, as LangGraph's savers do."""
    if isinstance(thread_ids, str):
        raise TypeError(f"{name} must be a sequence of IDs, not a str")
    return [str(thread_id) for thread_id in thread_ids]


def thread_documents_query(thread_id: str, keyspace: str) -> Query:
    """Query for every document of a thread with its key, as rows ``{"id": ..., "doc": {...}}``."""
    return f"SELECT META(d).id AS id, d AS doc FROM {keyspace} AS d WHERE d.thread_id = $1", [str(thread_id)]


def thread_refs_query(thread_id: str, keyspace: str) -> Query:
    """Query for the key, namespace and checkpoint id of every document of a thread (no payloads)."""
    return (
        f"SELECT META(d).id AS id, d.checkpoint_ns, d.checkpoint_id FROM {keyspace} AS d WHERE d.thread_id = $1",
        [str(thread_id)],
    )


def run_checkpoints_query(run_ids: Sequence[str], keyspace: str) -> Query:
    """Query for the checkpoints written by the given runs.

    ``thread_id IS NOT MISSING`` lets the recommended thread index serve the query, so no extra
    index is needed; it scans that index. Checkpoints written before ``run_id`` was stored as a
    field (before 2.2.0) are not found.
    """
    return (
        f"SELECT META(d).id AS id, d.thread_id, d.checkpoint_ns, d.checkpoint_id FROM {keyspace} AS d"
        " WHERE d.thread_id IS NOT MISSING AND d.run_id IN $1",
        [list(run_ids)],
    )


def checkpoint_write_ids_query(thread_id: str, checkpoint_ns: str, checkpoint_id: str, keyspace: str) -> Query:
    """Query for the keys of the pending writes of one checkpoint."""
    return (
        f"SELECT RAW META().id FROM {keyspace} WHERE thread_id = $1 AND checkpoint_ns = $2 AND checkpoint_id = $3",
        [thread_id, checkpoint_ns, checkpoint_id],
    )


def keep_latest_deletions(
    checkpoint_refs: Iterable[dict[str, Any]], write_refs: Iterable[dict[str, Any]]
) -> tuple[list[str], list[str]]:
    """Checkpoint keys and write keys ``prune(strategy="keep_latest")`` deletes from one thread.

    Keeps the latest checkpoint of each namespace (the one ``get_tuple`` loads: checkpoint ids
    sort by time) and its pending writes; everything else of the thread goes. ``checkpoint_refs``
    and ``write_refs`` are rows of ``thread_refs_query``.
    """
    checkpoint_refs = list(checkpoint_refs)
    latest: dict[str, str] = {}
    for ref in checkpoint_refs:
        ns = ref.get("checkpoint_ns", "")
        if ns not in latest or ref["checkpoint_id"] > latest[ns]:
            latest[ns] = ref["checkpoint_id"]
    kept = set(latest.items())

    def doomed(refs):
        return [ref["id"] for ref in refs if (ref.get("checkpoint_ns", ""), ref.get("checkpoint_id")) not in kept]

    return doomed(checkpoint_refs), doomed(write_refs)


def copied_checkpoint_document(doc: dict[str, Any], target_thread_id: str) -> tuple[str, dict[str, Any]]:
    """The key and document of a checkpoint copied to another thread (ids and parents unchanged)."""
    copy = {**doc, "thread_id": target_thread_id}
    return _key(target_thread_id, copy["checkpoint_ns"], copy["checkpoint_id"]), copy


def copied_write_document(doc: dict[str, Any], target_thread_id: str) -> tuple[str, dict[str, Any]]:
    """The key and document of a pending write copied to another thread."""
    copy = {**doc, "thread_id": target_thread_id}
    key = _key(target_thread_id, copy["checkpoint_ns"], copy["checkpoint_id"], copy.get("task_id"), copy.get("idx", 0))
    return key, copy


def list_checkpoints_query(
    config: RunnableConfig | None,
    keyspace: str,
    *,
    filter: dict[str, Any] | None = None,
    before: RunnableConfig | None = None,
    limit: int | None = None,
) -> Query:
    """Query for checkpoints, newest first.

    Metadata is stored encoded, so SQL++ cannot filter on it: ``filter`` is applied in
    Python by ``select_documents``. With a filter, the statement has no ``LIMIT``, because
    the limit has to count matching checkpoints, not rows.
    """
    query = f"SELECT * FROM {keyspace} WHERE 1=1"
    params: list[Any] = []

    if config is not None:
        query += " AND thread_id = $1 AND checkpoint_ns = $2"
        params.extend([config["configurable"]["thread_id"], config["configurable"].get("checkpoint_ns", "")])

    if before is not None:
        query += f" AND checkpoint_id < ${len(params) + 1}"
        params.append(before["configurable"]["checkpoint_id"])

    query += " ORDER BY checkpoint_id DESC"

    if limit is not None and not filter:
        # A parameter, not literal text, so every limit shares one prepared statement.
        query += f" LIMIT ${len(params) + 1}"
        params.append(int(limit))

    return query, params


def checkpoint_document(
    serde: SerializerProtocol,
    config: RunnableConfig,
    checkpoint: Checkpoint,
    metadata: CheckpointMetadata,
) -> tuple[str, dict[str, Any], RunnableConfig]:
    """Build the key and document for a checkpoint, and the config ``put`` returns."""
    thread_id = config["configurable"]["thread_id"]
    checkpoint_ns = config["configurable"]["checkpoint_ns"]
    checkpoint_id = checkpoint["id"]

    type_, checkpoint_bytes = serde.dumps_typed(checkpoint)
    serialized_checkpoint = _encode_binary(checkpoint_bytes) if checkpoint_bytes else checkpoint_bytes

    metadata_type, metadata_bytes = serde.dumps_typed(metadata)
    serialized_metadata = _encode_binary(metadata_bytes) if metadata_bytes else None

    doc = {
        "parent_checkpoint_id": config["configurable"].get("checkpoint_id"),
        "type": type_,
        "checkpoint": serialized_checkpoint,
        "metadata": serialized_metadata,
        "metadata_type": metadata_type,
        "thread_id": thread_id,
        "checkpoint_ns": checkpoint_ns,
        "checkpoint_id": checkpoint_id,
    }
    # A graph run merges config["metadata"] into the checkpoint metadata; a direct put() may not.
    # Key presence, not truthiness: a run_id the checkpoint's own metadata sets always wins.
    own_metadata = metadata or {}
    run_id = own_metadata["run_id"] if "run_id" in own_metadata else (config.get("metadata") or {}).get("run_id")
    if run_id is not None:
        # Metadata is stored encoded; delete_for_runs needs run_id where SQL++ can see it.
        doc["run_id"] = str(run_id)
    key = _key(thread_id, checkpoint_ns, checkpoint_id)
    next_config: RunnableConfig = {
        "configurable": {
            "thread_id": thread_id,
            "checkpoint_ns": checkpoint_ns,
            "checkpoint_id": checkpoint_id,
        }
    }
    return key, doc, next_config


def write_documents(
    serde: SerializerProtocol,
    config: RunnableConfig,
    writes: Sequence[tuple[str, Any]],
    task_id: str,
    task_path: str = "",
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield the key and document for each pending write.

    ``task_path`` is stored so pending writes can be returned in LangGraph's
    ``writes_sort_key`` order. Documents written before it was stored read it as ``""``.
    """
    thread_id = config["configurable"]["thread_id"]
    checkpoint_ns = config["configurable"]["checkpoint_ns"]
    checkpoint_id = config["configurable"]["checkpoint_id"]

    for idx, (channel, value) in enumerate(writes):
        type_, serialized_value = serde.dumps_typed(value)
        key = _key(thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
        yield (
            key,
            {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
                "task_id": task_id,
                "task_path": task_path,
                "idx": idx,
                "channel": channel,
                "type": type_,
                "value": _encode_binary(serialized_value),
            },
        )


def pending_write_from_document(serde: SerializerProtocol, doc: dict[str, Any]) -> PendingWrite | None:
    """Decode a pending-write document, or return None if it has no ``task_id``."""
    if "task_id" not in doc:
        return None
    return (
        doc["task_id"],
        doc["channel"],
        serde.loads_typed((doc["type"], _decode_binary(doc["value"]))),
    )


def pending_writes_from_documents(serde: SerializerProtocol, docs: Iterable[dict[str, Any]]) -> list[PendingWrite]:
    """Decode the pending-write documents of a checkpoint, skipping any without a ``task_id``.

    Returned in ``writes_sort_key`` order (task path, task id, index), the order in which
    LangGraph applies a super-step's writes.
    """
    decoded = []
    for doc in docs:
        write = pending_write_from_document(serde, doc)
        if write is None:
            logger.warning("'task_id' is not present in checkpoint_writes")
        else:
            sort_key = writes_sort_key(doc.get("task_path") or "", doc["task_id"], doc.get("idx", 0))
            decoded.append((sort_key, write))
    decoded.sort(key=lambda item: item[0])
    return [write for _, write in decoded]


def _metadata_from_document(serde: SerializerProtocol, doc: dict[str, Any]) -> CheckpointMetadata | None:
    if not doc.get("metadata"):
        return None
    return serde.loads_typed((doc.get("metadata_type", DEFAULT_METADATA_TYPE), _decode_binary(doc["metadata"])))


def metadata_matches(serde: SerializerProtocol, doc: dict[str, Any], filter: dict[str, Any] | None) -> bool:
    """Whether a checkpoint document's metadata has every key/value in ``filter``.

    Matches LangGraph's in-memory saver: each filter key must equal the top-level metadata value.
    """
    if not filter:
        return True
    metadata = _metadata_from_document(serde, doc) or {}
    return all(value == metadata.get(key) for key, value in filter.items())


def select_documents(
    serde: SerializerProtocol,
    docs: Iterable[dict[str, Any]],
    filter: dict[str, Any] | None,
    limit: int | None,
) -> Iterator[dict[str, Any]]:
    """The checkpoint documents ``list`` returns: those matching ``filter``, at most ``limit``."""
    remaining = None if limit is None else int(limit)
    if remaining is not None and remaining <= 0:
        return
    for doc in docs:
        if not metadata_matches(serde, doc, filter):
            continue
        yield doc
        if remaining is not None:
            remaining -= 1
            if remaining == 0:
                return


async def aselect_documents(
    serde: SerializerProtocol,
    docs: AsyncIterable[dict[str, Any]],
    filter: dict[str, Any] | None,
    limit: int | None,
) -> AsyncIterator[dict[str, Any]]:
    """Async ``select_documents``."""
    remaining = None if limit is None else int(limit)
    if remaining is not None and remaining <= 0:
        return
    async for doc in docs:
        if not metadata_matches(serde, doc, filter):
            continue
        yield doc
        if remaining is not None:
            remaining -= 1
            if remaining == 0:
                return


def checkpoint_tuple_from_document(
    serde: SerializerProtocol,
    doc: dict[str, Any],
    pending_writes: list[PendingWrite] | None = None,
) -> CheckpointTuple:
    """Decode a checkpoint document into a ``CheckpointTuple``.

    Documents without stored metadata decode with ``metadata=None``.
    """
    configurable = {
        "thread_id": doc["thread_id"],
        "checkpoint_ns": doc["checkpoint_ns"],
    }
    checkpoint = serde.loads_typed((doc["type"], _decode_binary(doc["checkpoint"])))
    metadata = _metadata_from_document(serde, doc)
    parent_checkpoint_id = doc.get("parent_checkpoint_id")
    return CheckpointTuple(
        {"configurable": {**configurable, "checkpoint_id": doc["checkpoint_id"]}},
        checkpoint,
        # None for documents without stored metadata, although LangGraph types it as required.
        cast(CheckpointMetadata, metadata),
        {"configurable": {**configurable, "checkpoint_id": parent_checkpoint_id}} if parent_checkpoint_id else None,
        pending_writes,
    )
