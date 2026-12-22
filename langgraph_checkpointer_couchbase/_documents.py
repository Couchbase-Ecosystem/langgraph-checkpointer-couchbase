"""Couchbase document and query layout shared by the sync and async savers.

``CouchbaseSaver`` and ``AsyncCouchbaseSaver`` differ only in how they talk to
Couchbase. Everything else lives here: the document keys, the document shape,
the SQL++ statements, and turning query rows back into ``CheckpointTuple``
values. Keeping it in one place stops the two savers from drifting apart, and
lets the layout be tested without a cluster.
"""
import logging
from typing import Any, AsyncIterable, AsyncIterator, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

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

Query = Tuple[str, List[Any]]
PendingWrite = Tuple[str, str, Any]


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
    params: List[Any] = [thread_id, checkpoint_ns]
    if checkpoint_id:
        query += " AND checkpoint_id = $3"
        params.append(checkpoint_id)
    query += " ORDER BY checkpoint_id DESC LIMIT 1"
    return query, params


def pending_writes_query(checkpoint_doc: Dict[str, Any], keyspace: str) -> Query:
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


def list_checkpoints_query(
    config: Optional[RunnableConfig],
    keyspace: str,
    *,
    filter: Optional[Dict[str, Any]] = None,
    before: Optional[RunnableConfig] = None,
    limit: Optional[int] = None,
) -> Query:
    """Query for checkpoints, newest first.

    Metadata is stored encoded, so SQL++ cannot filter on it: ``filter`` is applied in
    Python by ``select_documents``. With a filter, the statement has no ``LIMIT``, because
    the limit has to count matching checkpoints, not rows.
    """
    query = f"SELECT * FROM {keyspace} WHERE 1=1"
    params: List[Any] = []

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
) -> Tuple[str, Dict[str, Any], RunnableConfig]:
    """Build the key and document for a checkpoint, and the config ``put`` returns."""
    thread_id = config["configurable"]["thread_id"]
    checkpoint_ns = config["configurable"]["checkpoint_ns"]
    checkpoint_id = checkpoint["id"]

    type_, serialized_checkpoint = serde.dumps_typed(checkpoint)
    if serialized_checkpoint:
        serialized_checkpoint = _encode_binary(serialized_checkpoint)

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
    writes: Sequence[Tuple[str, Any]],
    task_id: str,
    task_path: str = "",
) -> Iterator[Tuple[str, Dict[str, Any]]]:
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
        yield key, {
            "thread_id": thread_id,
            "checkpoint_ns": checkpoint_ns,
            "checkpoint_id": checkpoint_id,
            "task_id": task_id,
            "task_path": task_path,
            "idx": idx,
            "channel": channel,
            "type": type_,
            "value": _encode_binary(serialized_value),
        }


def pending_write_from_document(serde: SerializerProtocol, doc: Dict[str, Any]) -> Optional[PendingWrite]:
    """Decode a pending-write document, or return None if it has no ``task_id``."""
    if "task_id" not in doc:
        return None
    return (
        doc["task_id"],
        doc["channel"],
        serde.loads_typed((doc["type"], _decode_binary(doc["value"]))),
    )


def pending_writes_from_documents(
    serde: SerializerProtocol, docs: Iterable[Dict[str, Any]]
) -> List[PendingWrite]:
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


def _metadata_from_document(serde: SerializerProtocol, doc: Dict[str, Any]) -> Optional[CheckpointMetadata]:
    if not doc.get("metadata"):
        return None
    return serde.loads_typed((doc.get("metadata_type", DEFAULT_METADATA_TYPE), _decode_binary(doc["metadata"])))


def metadata_matches(serde: SerializerProtocol, doc: Dict[str, Any], filter: Optional[Dict[str, Any]]) -> bool:
    """Whether a checkpoint document's metadata has every key/value in ``filter``.

    Matches LangGraph's in-memory saver: each filter key must equal the top-level metadata value.
    """
    if not filter:
        return True
    metadata = _metadata_from_document(serde, doc) or {}
    return all(value == metadata.get(key) for key, value in filter.items())


def select_documents(
    serde: SerializerProtocol,
    docs: Iterable[Dict[str, Any]],
    filter: Optional[Dict[str, Any]],
    limit: Optional[int],
) -> Iterator[Dict[str, Any]]:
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
    docs: AsyncIterable[Dict[str, Any]],
    filter: Optional[Dict[str, Any]],
    limit: Optional[int],
) -> AsyncIterator[Dict[str, Any]]:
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
    doc: Dict[str, Any],
    pending_writes: Optional[List[PendingWrite]] = None,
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
        metadata,
        {"configurable": {**configurable, "checkpoint_id": parent_checkpoint_id}} if parent_checkpoint_id else None,
        pending_writes,
    )
