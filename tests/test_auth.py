"""Offline tests for authentication and collection setup. No Couchbase cluster is needed."""

import warnings
from types import SimpleNamespace
from unittest import mock

import pytest
from couchbase.auth import JwtAuthenticator, PasswordAuthenticator
from couchbase.exceptions import (
    AmbiguousTimeoutException,
    CollectionAlreadyExistsException,
    CollectionNotFoundException,
    CouchbaseException,
    UnAmbiguousTimeoutException,
)

from langgraph_checkpointer_couchbase import (
    AsyncCouchbaseSaver,
    CouchbaseSaver,
    MissingCollectionsError,
    async_cb_saver,
    couchbase_saver,
)
from langgraph_checkpointer_couchbase import _connection as connection

TARGET = dict(cb_conn_str="couchbases://localhost", bucket_name="b", scope_name="s")
PLAIN_TARGET = {**TARGET, "cb_conn_str": "couchbase://localhost"}
NAMES = ("checkpoints", "checkpoint_writes")


def denied():
    return CouchbaseException(message="user is not authorized to create collections")


def scopes_with(*collection_names, scope="s"):
    return [
        SimpleNamespace(name="_default", collections=[SimpleNamespace(name="checkpoints")]),
        SimpleNamespace(name=scope, collections=[SimpleNamespace(name=n) for n in collection_names]),
    ]


# --- choosing the authenticator ---


def test_jwt_token_gives_jwt_authenticator():
    assert isinstance(connection.authenticator(None, None, "token"), JwtAuthenticator)


def test_username_and_password_give_password_authenticator():
    assert isinstance(connection.authenticator("user", "pass", None), PasswordAuthenticator)


@pytest.mark.parametrize(
    "username, password, token",
    [
        (None, None, None),
        ("user", "pass", "token"),
        ("user", None, "token"),
        ("user", None, None),
        (None, "pass", None),
    ],
)
def test_invalid_credential_combinations_raise(username, password, token):
    with pytest.raises(ValueError):
        connection.authenticator(username, password, token)


# --- from_conn_info wiring ---


@pytest.fixture
def sync_cluster():
    with (
        mock.patch.object(couchbase_saver, "Cluster") as cluster_cls,
        mock.patch.object(couchbase_saver, "ClusterOptions") as options_cls,
    ):
        yield cluster_cls, options_cls


def test_sync_from_conn_info_with_jwt(sync_cluster):
    cluster_cls, options_cls = sync_cluster
    with CouchbaseSaver.from_conn_info(cb_jwt_token="token", **TARGET) as saver:
        assert saver.cluster is cluster_cls.return_value
    assert isinstance(options_cls.call_args.args[0], JwtAuthenticator)
    cluster_cls.return_value.close.assert_called_once()


def test_sync_from_conn_info_with_password(sync_cluster):
    _, options_cls = sync_cluster
    with CouchbaseSaver.from_conn_info(cb_username="user", cb_password="pass", **TARGET):
        pass
    assert isinstance(options_cls.call_args.args[0], PasswordAuthenticator)


def test_sync_from_conn_info_rejects_both_before_connecting(sync_cluster):
    cluster_cls, _ = sync_cluster
    with pytest.raises(ValueError):
        with CouchbaseSaver.from_conn_info(cb_username="u", cb_password="p", cb_jwt_token="t", **TARGET):
            pass
    cluster_cls.assert_not_called()


def fake_async_cluster():
    cluster = mock.MagicMock()
    cluster.close = mock.AsyncMock()
    bucket = cluster.bucket.return_value
    bucket.on_connect = mock.AsyncMock()
    bucket.collections.return_value.create_collection = mock.AsyncMock()
    return cluster


@pytest.mark.asyncio
async def test_async_from_conn_info_with_jwt():
    cluster = fake_async_cluster()
    with (
        mock.patch.object(async_cb_saver.ACluster, "connect", mock.AsyncMock(return_value=cluster)),
        mock.patch.object(async_cb_saver, "ClusterOptions") as options_cls,
    ):
        async with AsyncCouchbaseSaver.from_conn_info(cb_jwt_token="token", **TARGET) as saver:
            assert saver.cluster is cluster
    assert isinstance(options_cls.call_args.args[0], JwtAuthenticator)
    cluster.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_async_from_conn_info_with_password():
    cluster = fake_async_cluster()
    with (
        mock.patch.object(async_cb_saver.ACluster, "connect", mock.AsyncMock(return_value=cluster)),
        mock.patch.object(async_cb_saver, "ClusterOptions") as options_cls,
    ):
        async with AsyncCouchbaseSaver.from_conn_info(cb_username="user", cb_password="pass", **TARGET):
            pass
    assert isinstance(options_cls.call_args.args[0], PasswordAuthenticator)


@pytest.mark.asyncio
async def test_async_from_conn_info_rejects_missing_credentials_before_connecting():
    connect = mock.AsyncMock()
    with mock.patch.object(async_cb_saver.ACluster, "connect", connect):
        with pytest.raises(ValueError):
            async with AsyncCouchbaseSaver.from_conn_info(**TARGET):
                pass
    connect.assert_not_called()


def test_sync_jwt_without_tls_warns(sync_cluster):
    with pytest.warns(UserWarning, match="couchbases://"):
        with CouchbaseSaver.from_conn_info(cb_jwt_token="token", **PLAIN_TARGET):
            pass


@pytest.mark.asyncio
async def test_async_jwt_without_tls_warns():
    cluster = fake_async_cluster()
    with mock.patch.object(async_cb_saver.ACluster, "connect", mock.AsyncMock(return_value=cluster)):
        with pytest.warns(UserWarning, match="couchbases://"):
            async with AsyncCouchbaseSaver.from_conn_info(cb_jwt_token="token", **PLAIN_TARGET):
                pass


@pytest.mark.parametrize(
    "conn_str, creds",
    [
        ("couchbases://localhost", dict(cb_jwt_token="token")),
        ("COUCHBASES://localhost?tls_verify=none", dict(cb_jwt_token="token")),
        ("couchbase://localhost", dict(cb_username="user", cb_password="pass")),
    ],
)
def test_no_tls_warning_when_not_needed(sync_cluster, conn_str, creds):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with CouchbaseSaver.from_conn_info(**{**TARGET, "cb_conn_str": conn_str}, **creds):
            pass


# --- update_jwt_token ---


def test_sync_update_jwt_token_sets_jwt_authenticator():
    saver = CouchbaseSaver(mock.MagicMock(), "b", "s", *NAMES)
    saver.update_jwt_token("fresh")
    (auth,), _ = saver.cluster.set_authenticator.call_args
    assert isinstance(auth, JwtAuthenticator)


def test_async_update_jwt_token_sets_jwt_authenticator():
    saver = AsyncCouchbaseSaver(mock.MagicMock(), "b", "s", *NAMES)
    saver.update_jwt_token("fresh")
    (auth,), _ = saver.cluster.set_authenticator.call_args
    assert isinstance(auth, JwtAuthenticator)


# --- create_collections fallback (sync) ---


def sync_cluster_where(create=None, get_all_scopes=None, exists=None):
    cluster = mock.MagicMock()
    manager = cluster.bucket.return_value.collections.return_value
    manager.create_collection.side_effect = create
    if isinstance(get_all_scopes, Exception):
        manager.get_all_scopes.side_effect = get_all_scopes
    else:
        manager.get_all_scopes.return_value = get_all_scopes
    cluster.bucket.return_value.scope.return_value.collection.return_value.exists.side_effect = exists
    return cluster


def test_sync_already_existing_collections_are_fine():
    cluster = sync_cluster_where(create=CollectionAlreadyExistsException(message="exists"))
    CouchbaseSaver(cluster, "b", "s", *NAMES)
    cluster.bucket.return_value.collections.return_value.get_all_scopes.assert_not_called()


def test_sync_permission_error_continues_when_collections_exist():
    cluster = sync_cluster_where(create=denied(), get_all_scopes=scopes_with(*NAMES))
    saver = CouchbaseSaver(cluster, "b", "s", *NAMES)
    assert saver.checkpoints_collection is not None


def test_sync_permission_error_raises_naming_missing_collections():
    cluster = sync_cluster_where(create=denied(), get_all_scopes=scopes_with("checkpoints"))
    with pytest.raises(MissingCollectionsError, match="'checkpoint_writes'") as excinfo:
        CouchbaseSaver(cluster, "b", "s", *NAMES)
    assert "scope_admin[b]" in str(excinfo.value)
    assert "'checkpoints'" not in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, CouchbaseException)


def test_sync_falls_back_to_probe_when_scopes_cannot_be_listed():
    cluster = sync_cluster_where(create=denied(), get_all_scopes=denied(), exists=None)
    CouchbaseSaver(cluster, "b", "s", *NAMES)


def test_sync_probe_reports_missing_collection():
    cluster = sync_cluster_where(
        create=denied(), get_all_scopes=denied(), exists=CollectionNotFoundException(message="missing")
    )
    with pytest.raises(MissingCollectionsError, match="'checkpoints', 'checkpoint_writes'"):
        CouchbaseSaver(cluster, "b", "s", *NAMES)


# --- create_collections fallback (async) ---


def async_saver_where(create=None, get_all_scopes=None, exists=None):
    cluster = mock.MagicMock()
    manager = cluster.bucket.return_value.collections.return_value
    manager.create_collection = mock.AsyncMock(side_effect=create)
    if isinstance(get_all_scopes, Exception):
        manager.get_all_scopes = mock.AsyncMock(side_effect=get_all_scopes)
    else:
        manager.get_all_scopes = mock.AsyncMock(return_value=get_all_scopes)
    cluster.bucket.return_value.scope.return_value.collection.return_value.exists = mock.AsyncMock(side_effect=exists)
    return AsyncCouchbaseSaver(cluster, "b", "s", *NAMES)


@pytest.mark.asyncio
async def test_async_permission_error_continues_when_collections_exist():
    saver = async_saver_where(create=denied(), get_all_scopes=scopes_with(*NAMES))
    await saver.create_collections()
    assert saver.checkpoint_writes_collection is not None


@pytest.mark.asyncio
async def test_async_permission_error_raises_naming_missing_collections():
    saver = async_saver_where(create=denied(), get_all_scopes=scopes_with("checkpoint_writes"))
    with pytest.raises(MissingCollectionsError, match="'checkpoints'"):
        await saver.create_collections()


@pytest.mark.asyncio
async def test_async_probe_reports_missing_collection():
    saver = async_saver_where(
        create=denied(), get_all_scopes=denied(), exists=CollectionNotFoundException(message="missing")
    )
    with pytest.raises(MissingCollectionsError):
        await saver.create_collections()


def timeout(exception_type, retry_reasons):
    error = exception_type(message="timed out")
    context = SimpleNamespace(retry_reasons=set(retry_reasons))
    return error, mock.patch.object(
        exception_type, "error_context", new_callable=mock.PropertyMock, return_value=context
    )


@pytest.mark.parametrize("exception_type", [AmbiguousTimeoutException, UnAmbiguousTimeoutException])
def test_timeout_on_outdated_collection_means_missing(exception_type):
    # What SDK 4.6 (ambiguous) and 4.7 (unambiguous) raise for KV on a missing collection.
    error, patch = timeout(exception_type, {"key_value_collection_outdated"})
    with patch:
        assert connection.is_missing_collection_error(error)


def test_other_timeouts_and_errors_do_not_mean_missing():
    error, patch = timeout(UnAmbiguousTimeoutException, {"kv_temporary_failure"})
    with patch:
        assert not connection.is_missing_collection_error(error)
    assert not connection.is_missing_collection_error(denied())
    assert connection.is_missing_collection_error(CollectionNotFoundException(message="missing"))


def test_sync_probe_treats_collection_timeout_as_missing():
    error, patch = timeout(UnAmbiguousTimeoutException, {"key_value_collection_outdated"})
    with patch:
        cluster = sync_cluster_where(create=denied(), get_all_scopes=denied(), exists=error)
        with pytest.raises(MissingCollectionsError, match="'checkpoints', 'checkpoint_writes'"):
            CouchbaseSaver(cluster, "b", "s", *NAMES)


def test_sync_probe_reraises_unrelated_errors():
    unrelated = CouchbaseException(message="node down")
    cluster = sync_cluster_where(create=denied(), get_all_scopes=denied(), exists=unrelated)
    with pytest.raises(CouchbaseException, match="node down"):
        CouchbaseSaver(cluster, "b", "s", *NAMES)


def test_missing_from_scopes_only_looks_in_the_named_scope():
    # "checkpoints" exists in _default but not in "s".
    assert connection.missing_from_scopes(scopes_with("checkpoint_writes"), "s", NAMES) == ["checkpoints"]
    assert connection.missing_from_scopes([], "s", NAMES) == list(NAMES)
