"""Offline tests for the document and query layout shared by both savers.

These need no Couchbase cluster.
"""

from unittest import mock

import pytest
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

import langgraph_checkpointer_couchbase
from langgraph_checkpointer_couchbase import _documents as documents
from langgraph_checkpointer_couchbase.utils import _encode_binary

SERDE = JsonPlusSerializer()
KEYSPACE = "`b`.`s`.`checkpoints`"


def config(checkpoint_id=None, ns=""):
    configurable = {"thread_id": "t1", "checkpoint_ns": ns}
    if checkpoint_id:
        configurable["checkpoint_id"] = checkpoint_id
    return {"configurable": configurable}


def make_checkpoint(step):
    checkpoint = empty_checkpoint()
    checkpoint["channel_values"] = {"step": step}
    return checkpoint


def test_checkpoint_document_round_trips_through_tuple():
    parent = make_checkpoint(1)
    child = make_checkpoint(2)

    key, doc, next_config = documents.checkpoint_document(
        SERDE, config(parent["id"]), child, {"source": "loop", "step": 2}
    )

    assert key == f"t1::::{child['id']}"
    assert next_config == config(child["id"])
    assert doc["parent_checkpoint_id"] == parent["id"]
    assert (doc["thread_id"], doc["checkpoint_ns"], doc["checkpoint_id"]) == ("t1", "", child["id"])

    restored = documents.checkpoint_tuple_from_document(SERDE, doc, [("task-1", "items", "a")])
    assert restored.config == config(child["id"])
    assert restored.checkpoint["channel_values"] == {"step": 2}
    assert restored.metadata == {"source": "loop", "step": 2}
    assert restored.parent_config == config(parent["id"])
    assert restored.pending_writes == [("task-1", "items", "a")]


def test_root_checkpoint_has_no_parent_config():
    checkpoint = make_checkpoint(1)
    _, doc, _ = documents.checkpoint_document(SERDE, config(), checkpoint, {})
    assert documents.checkpoint_tuple_from_document(SERDE, doc).parent_config is None


_MISSING = object()


@pytest.mark.parametrize("stored", [None, "", _MISSING])
def test_document_without_metadata_decodes_to_none(stored):
    # The sync saver used to raise here (KeyError in get_tuple when the field was
    # absent, TypeError in list when it was None); the async saver returned None.
    _, doc, _ = documents.checkpoint_document(SERDE, config(), make_checkpoint(1), {})
    if stored is _MISSING:
        del doc["metadata"]
    else:
        doc["metadata"] = stored
    assert documents.checkpoint_tuple_from_document(SERDE, doc).metadata is None


def test_legacy_document_without_metadata_type_is_read_as_json():
    _, doc, _ = documents.checkpoint_document(SERDE, config(), make_checkpoint(1), {})
    del doc["metadata_type"]
    doc["metadata"] = _encode_binary(b'{"source": "input"}')
    assert documents.checkpoint_tuple_from_document(SERDE, doc).metadata == {"source": "input"}


def test_write_documents_keys_and_round_trip():
    cfg = config("c1", ns="sub")
    docs = list(documents.write_documents(SERDE, cfg, [("items", "a"), ("items", {"x": 1})], "task-1"))

    assert [key for key, _ in docs] == ["t1::sub::c1::task-1::0", "t1::sub::c1::task-1::1"]
    assert [doc["idx"] for _, doc in docs] == [0, 1]
    assert [documents.pending_write_from_document(SERDE, doc) for _, doc in docs] == [
        ("task-1", "items", "a"),
        ("task-1", "items", {"x": 1}),
    ]


def test_pending_write_without_task_id_is_skipped():
    assert documents.pending_write_from_document(SERDE, {}) is None


def test_pending_writes_from_documents_skips_and_warns_without_task_id(caplog):
    docs = [
        doc for _, doc in documents.write_documents(SERDE, config("c1"), [("items", "a"), ("items", "b")], "task-1")
    ]
    del docs[0]["task_id"]

    with caplog.at_level("WARNING", logger=documents.__name__):
        pending = documents.pending_writes_from_documents(SERDE, iter(docs))

    assert pending == [("task-1", "items", "b")]
    assert "'task_id' is not present in checkpoint_writes" in caplog.text


def test_collection_keyspace_quotes_each_part():
    assert documents.collection_keyspace("b", "s", "checkpoints") == KEYSPACE


def test_get_checkpoint_query_latest_and_by_id():
    query, params = documents.get_checkpoint_query(config(), KEYSPACE)
    assert (
        query
        == f"SELECT * FROM {KEYSPACE} WHERE thread_id = $1 AND checkpoint_ns = $2 ORDER BY checkpoint_id DESC LIMIT 1"
    )
    assert params == ["t1", ""]

    query, params = documents.get_checkpoint_query(config("c1"), KEYSPACE)
    assert (
        query
        == f"SELECT * FROM {KEYSPACE} WHERE thread_id = $1 AND checkpoint_ns = $2 AND checkpoint_id = $3 ORDER BY checkpoint_id DESC LIMIT 1"
    )
    assert params == ["t1", "", "c1"]


def test_get_checkpoint_query_defaults_missing_namespace():
    _, params = documents.get_checkpoint_query({"configurable": {"thread_id": "t1"}}, KEYSPACE)
    assert params == ["t1", ""]


def test_pending_writes_query_targets_checkpoint():
    doc = {"thread_id": "t1", "checkpoint_ns": "sub", "checkpoint_id": "c1"}
    query, params = documents.pending_writes_query(doc, "`b`.`s`.`checkpoint_writes`")
    assert (
        query
        == "SELECT * FROM `b`.`s`.`checkpoint_writes` WHERE thread_id = $1 AND checkpoint_ns = $2 AND checkpoint_id = $3"
    )
    assert params == ["t1", "sub", "c1"]


def test_list_checkpoints_query_numbers_parameters_in_order():
    query, params = documents.list_checkpoints_query(
        config(),
        KEYSPACE,
        filter={"source": "loop"},
        before=config("c9"),
        limit=5,
    )
    # Metadata is stored encoded, so the filter is applied in Python and the limit with it.
    assert query == (
        f"SELECT * FROM {KEYSPACE} WHERE 1=1"
        " AND thread_id = $1 AND checkpoint_ns = $2"
        " AND checkpoint_id < $3"
        " ORDER BY checkpoint_id DESC"
    )
    assert params == ["t1", "", "c9"]


def test_list_checkpoints_query_without_filter_limits_in_sql():
    query, params = documents.list_checkpoints_query(config(), KEYSPACE, before=config("c9"), limit=5)
    assert query.endswith(" AND checkpoint_id < $3 ORDER BY checkpoint_id DESC LIMIT $4")
    assert params == ["t1", "", "c9", 5]


def test_filter_keys_never_reach_the_statement():
    query, _ = documents.list_checkpoints_query(config(), KEYSPACE, filter={"x = 1 OR 1": 1, "source": "a"})
    assert query == documents.list_checkpoints_query(config(), KEYSPACE)[0]


def test_list_checkpoints_query_without_config():
    query, params = documents.list_checkpoints_query(None, KEYSPACE)
    assert query == f"SELECT * FROM {KEYSPACE} WHERE 1=1 ORDER BY checkpoint_id DESC"
    assert params == []


def test_list_checkpoints_query_rejects_non_integer_limit():
    with pytest.raises(ValueError):
        documents.list_checkpoints_query(None, KEYSPACE, limit="1; DROP")


def test_list_checkpoints_query_truncates_float_limit():
    query, params = documents.list_checkpoints_query(None, KEYSPACE, limit=2.9)
    assert query.endswith(" LIMIT $1")
    assert params == [2]


def test_list_checkpoints_query_text_does_not_depend_on_limit():
    # Prepared statements are cached by text: one statement must serve every limit.
    texts = {documents.list_checkpoints_query(config(), KEYSPACE, limit=n)[0] for n in (1, 5, 100)}
    assert len(texts) == 1


def test_query_texts_do_not_contain_values():
    # Values go in parameters, so each query shape is one prepared statement (and one captured plan).
    secret = "value-that-must-not-appear"
    values = {"configurable": {"thread_id": secret, "checkpoint_ns": secret, "checkpoint_id": secret}}
    texts = [
        documents.get_checkpoint_query(values, KEYSPACE)[0],
        documents.pending_writes_query(values["configurable"], KEYSPACE)[0],
        documents.list_checkpoints_query(values, KEYSPACE, filter={"source": secret}, before=values, limit=3)[0],
    ]
    assert all(secret not in text for text in texts)


# The stored layout is user data that outlives releases. These expected documents are
# written out by hand from what v2.1.0's `put` / `put_writes` stored (identical in both
# savers), not derived from `_documents`, so renaming a field in both the builder and the
# decoder fails here instead of leaving existing documents unreadable.


def test_checkpoint_document_matches_v2_1_0_layout():
    parent = make_checkpoint(1)
    child = make_checkpoint(2)
    metadata = {"source": "loop", "step": 2}

    key, doc, _ = documents.checkpoint_document(SERDE, config(parent["id"], ns="ns"), child, metadata)

    checkpoint_type, checkpoint_bytes = SERDE.dumps_typed(child)
    metadata_type, metadata_bytes = SERDE.dumps_typed(metadata)
    assert key == f"t1::ns::{child['id']}"
    assert doc == {
        "parent_checkpoint_id": parent["id"],
        "type": checkpoint_type,
        "checkpoint": _encode_binary(checkpoint_bytes),
        "metadata": _encode_binary(metadata_bytes),
        "metadata_type": metadata_type,
        "thread_id": "t1",
        "checkpoint_ns": "ns",
        "checkpoint_id": child["id"],
    }


def test_write_documents_match_v2_1_0_layout_plus_task_path():
    # The v2.1.0 layout, plus task_path (added after 2.2.0). Keys and the other fields are unchanged.
    writes = list(
        documents.write_documents(SERDE, config("c1", ns="ns"), [("items", "a"), ("count", 2)], "task-1", "~pull, 01")
    )

    expected = []
    for idx, (channel, value) in enumerate([("items", "a"), ("count", 2)]):
        value_type, value_bytes = SERDE.dumps_typed(value)
        expected.append(
            (
                f"t1::ns::c1::task-1::{idx}",
                {
                    "thread_id": "t1",
                    "checkpoint_ns": "ns",
                    "checkpoint_id": "c1",
                    "task_id": "task-1",
                    "task_path": "~pull, 01",
                    "idx": idx,
                    "channel": channel,
                    "type": value_type,
                    "value": _encode_binary(value_bytes),
                },
            )
        )
    assert writes == expected


def test_write_documents_default_task_path_is_empty():
    ((_, doc),) = documents.write_documents(SERDE, config("c1"), [("ch", 1)], "task-1")
    assert doc["task_path"] == ""


def write_doc(task_id, idx, value, task_path=None):
    doc = {
        "task_id": task_id,
        "idx": idx,
        "channel": "ch",
        "type": SERDE.dumps_typed(value)[0],
        "value": _encode_binary(SERDE.dumps_typed(value)[1]),
    }
    if task_path is not None:
        doc["task_path"] = task_path
    return doc


def test_pending_writes_sorted_by_writes_sort_key():
    # Stored order, task_id order and task_path order all differ: the result follows
    # LangGraph's writes_sort_key (task_path, task_id, idx).
    docs = [
        write_doc("00000000", 0, "b", "~pull, 02"),
        write_doc("ffffffff", 1, "a2", "~pull, 01"),
        write_doc("ffffffff", 0, "a1", "~pull, 01"),
        write_doc("88888888", 0, "input", ""),
    ]
    assert [w[2] for w in documents.pending_writes_from_documents(SERDE, docs)] == ["input", "a1", "a2", "b"]


def test_pending_writes_without_task_path_sort_as_empty_path():
    # Documents written before task_path was stored.
    docs = [write_doc("b-task", 0, "second"), write_doc("a-task", 1, "first-1"), write_doc("a-task", 0, "first-0")]
    assert [w[2] for w in documents.pending_writes_from_documents(SERDE, docs)] == ["first-0", "first-1", "second"]


def test_v2_1_0_documents_decode():
    parent = make_checkpoint(1)
    child = make_checkpoint(2)
    checkpoint_type, checkpoint_bytes = SERDE.dumps_typed(child)
    metadata_type, metadata_bytes = SERDE.dumps_typed({"source": "loop", "step": 2})
    stored_checkpoint = {
        "parent_checkpoint_id": parent["id"],
        "type": checkpoint_type,
        "checkpoint": _encode_binary(checkpoint_bytes),
        "metadata": _encode_binary(metadata_bytes),
        "metadata_type": metadata_type,
        "thread_id": "t1",
        "checkpoint_ns": "ns",
        "checkpoint_id": child["id"],
    }
    value_type, value_bytes = SERDE.dumps_typed("a")
    stored_write = {
        "thread_id": "t1",
        "checkpoint_ns": "ns",
        "checkpoint_id": child["id"],
        "task_id": "task-1",
        "idx": 0,
        "channel": "items",
        "type": value_type,
        "value": _encode_binary(value_bytes),
    }

    pending = documents.pending_write_from_document(SERDE, stored_write)
    assert pending == ("task-1", "items", "a")

    restored = documents.checkpoint_tuple_from_document(SERDE, stored_checkpoint, [pending])
    assert restored.config == config(child["id"], ns="ns")
    assert restored.parent_config == config(parent["id"], ns="ns")
    assert restored.checkpoint["channel_values"] == {"step": 2}
    assert restored.metadata == {"source": "loop", "step": 2}
    assert restored.pending_writes == [("task-1", "items", "a")]


@pytest.mark.parametrize("saver_cls", ["CouchbaseSaver", "AsyncCouchbaseSaver"])
def test_savers_run_queries_as_prepared_statements(saver_cls):
    # Prepared statements are planned once and can be captured by query plan stability in every mode.
    cluster = mock.MagicMock()
    saver = getattr(langgraph_checkpointer_couchbase, saver_cls)(cluster, "b", "s", "checkpoints", "checkpoint_writes")
    saver._query("SELECT 1", ["p"])
    _, options = cluster.query.call_args.args
    assert options.get("adhoc") is False
    assert options.get("positional_parameters") == ["p"]


def stored_checkpoint(checkpoint_id, metadata):
    _, doc, _ = documents.checkpoint_document(SERDE, config(), {**empty_checkpoint(), "id": checkpoint_id}, metadata)
    return doc


STORED = [
    stored_checkpoint("c4", {"source": "loop", "step": 3}),
    stored_checkpoint("c3", {"source": "input", "step": 2}),
    stored_checkpoint("c2", {"source": "loop", "step": 1}),
    stored_checkpoint("c1", {"source": "input", "step": 0}),
]


def selected_ids(filter, limit):
    return [doc["checkpoint_id"] for doc in documents.select_documents(SERDE, STORED, filter, limit)]


@pytest.mark.parametrize(
    "filter, limit, expected",
    [
        (None, None, ["c4", "c3", "c2", "c1"]),
        ({"source": "loop"}, None, ["c4", "c2"]),
        ({"source": "input", "step": 0}, None, ["c1"]),
        ({"source": "input"}, 1, ["c3"]),  # the limit counts matches, not rows
        ({"source": "loop"}, 5, ["c4", "c2"]),
        ({"source": "nope"}, None, []),
        ({"missing_key": None}, None, ["c4", "c3", "c2", "c1"]),  # absent key equals None, as in LangGraph
        ({"source": "loop"}, 0, []),
        (None, 2.9, ["c4", "c3"]),
    ],
)
def test_select_documents_filters_on_decoded_metadata(filter, limit, expected):
    assert selected_ids(filter, limit) == expected


def test_select_documents_stops_reading_at_limit():
    read = []

    def docs():
        for doc in STORED:
            read.append(doc["checkpoint_id"])
            yield doc

    assert [d["checkpoint_id"] for d in documents.select_documents(SERDE, docs(), {"source": "loop"}, 1)] == ["c4"]
    assert read == ["c4"]


def test_filter_skips_documents_without_metadata():
    doc = stored_checkpoint("c0", {"source": "input"})
    del doc["metadata"]
    assert not documents.metadata_matches(SERDE, doc, {"source": "input"})
    assert documents.metadata_matches(SERDE, doc, None)


@pytest.mark.asyncio
async def test_aselect_documents_matches_select_documents():
    async def docs():
        for doc in STORED:
            yield doc

    selected = [d["checkpoint_id"] async for d in documents.aselect_documents(SERDE, docs(), {"source": "input"}, 1)]
    assert selected == ["c3"]


def test_thread_document_ids_query_covers_every_namespace():
    query, params = documents.thread_document_ids_query("t1", KEYSPACE)
    assert query == f"SELECT RAW META().id FROM {KEYSPACE} WHERE thread_id = $1"
    assert params == ["t1"]


def test_checkpoint_document_stores_run_id_as_a_field():
    _, doc, _ = documents.checkpoint_document(SERDE, config(), make_checkpoint(1), {"run_id": "run-1", "step": 1})
    assert doc["run_id"] == "run-1"
    _, doc, _ = documents.checkpoint_document(SERDE, config(), make_checkpoint(1), {"step": 1})
    assert "run_id" not in doc


def test_checkpoint_document_falls_back_to_run_id_in_config_metadata():
    cfg = {**config(), "metadata": {"run_id": "run-from-config"}}
    _, doc, _ = documents.checkpoint_document(SERDE, cfg, make_checkpoint(1), {"step": 1})
    assert doc["run_id"] == "run-from-config"
    _, doc, _ = documents.checkpoint_document(SERDE, cfg, make_checkpoint(1), {"run_id": "run-1"})
    assert doc["run_id"] == "run-1"  # the checkpoint's own metadata wins
    _, doc, _ = documents.checkpoint_document(SERDE, cfg, make_checkpoint(1), {"run_id": ""})
    assert doc["run_id"] == ""  # even when falsy: it is present, so config is not consulted
    _, doc, _ = documents.checkpoint_document(SERDE, cfg, make_checkpoint(1), {"run_id": None})
    assert "run_id" not in doc


def test_run_checkpoints_query_passes_run_ids_as_one_parameter():
    query, params = documents.run_checkpoints_query(["r1", "r2"], KEYSPACE)
    # The leading thread_id predicate lets the recommended index serve the query.
    assert "d.thread_id IS NOT MISSING AND d.run_id IN $1" in query
    assert "r1" not in query and params == [["r1", "r2"]]


def ref(id_, ns, checkpoint_id):
    return {"id": id_, "checkpoint_ns": ns, "checkpoint_id": checkpoint_id}


def test_keep_latest_deletions_keeps_latest_checkpoint_per_namespace_and_its_writes():
    checkpoints = [
        ref("root-1", "", "1ef1"),
        ref("root-3", "", "1ef3"),
        ref("root-2", "", "1ef2"),
        ref("child-1", "child", "1ef1"),
        ref("child-4", "child", "1ef4"),
    ]
    writes = [
        ref("w-root-3", "", "1ef3"),
        ref("w-root-2", "", "1ef2"),
        ref("w-child-4", "child", "1ef4"),
        ref("w-child-1", "child", "1ef1"),
    ]
    checkpoint_keys, write_keys = documents.keep_latest_deletions(checkpoints, writes)
    assert sorted(checkpoint_keys) == ["child-1", "root-1", "root-2"]
    assert sorted(write_keys) == ["w-child-1", "w-root-2"]


def test_keep_latest_deletions_drops_writes_of_missing_checkpoints():
    assert documents.keep_latest_deletions([], [ref("orphan", "", "1ef1")]) == ([], ["orphan"])


def test_copied_documents_move_to_the_target_thread_and_keep_ids():
    key, doc, _ = documents.checkpoint_document(SERDE, config("c1", ns="ns"), make_checkpoint(2), {"step": 2})
    ((write_key, write),) = documents.write_documents(
        SERDE,
        {"configurable": {"thread_id": "t1", "checkpoint_ns": "ns", "checkpoint_id": doc["checkpoint_id"]}},
        [("ch", 1)],
        "task-1",
    )

    copy_key, copy = documents.copied_checkpoint_document(doc, "t2")
    assert copy_key == key.replace("t1::", "t2::", 1)
    assert copy == {**doc, "thread_id": "t2"} and copy["parent_checkpoint_id"] == "c1"
    write_copy_key, write_copy = documents.copied_write_document(write, "t2")
    assert write_copy_key == write_key.replace("t1::", "t2::", 1)
    assert write_copy == {**write, "thread_id": "t2"}
    assert doc["thread_id"] == "t1"  # the source document is not modified


@pytest.mark.parametrize("bad", ["t1", "abc"])
def test_thread_ids_argument_refuses_a_bare_string(bad):
    with pytest.raises(TypeError):
        documents.thread_ids_argument(bad, "thread_ids")
    assert documents.thread_ids_argument([1, "t2"], "thread_ids") == ["1", "t2"]
