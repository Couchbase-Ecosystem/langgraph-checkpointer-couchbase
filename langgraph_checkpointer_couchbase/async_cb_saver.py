import logging
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Any

from acouchbase.bucket import Bucket as ABucket
from acouchbase.cluster import Cluster as ACluster
from couchbase.auth import JwtAuthenticator
from couchbase.exceptions import CollectionAlreadyExistsException, CouchbaseException, DocumentNotFoundException
from couchbase.n1ql import QueryScanConsistency
from couchbase.options import ClusterOptions, ExistsOptions, QueryOptions, RemoveOptions, UpsertOptions
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)

from . import _connection as connection
from . import _documents as documents
from ._documents import DEFAULT_METADATA_TYPE  # noqa: F401  (kept importable from this module)

logger = logging.getLogger(__name__)

# Default timeout for database operations
DEFAULT_TIMEOUT = timedelta(seconds=5)


class AsyncCouchbaseSaver(BaseCheckpointSaver):
    """A checkpoint saver that stores checkpoints in a Couchbase database."""

    cluster: ACluster
    bucket: ABucket

    def __init__(
        self,
        cluster: ACluster,
        bucket_name: str,
        scope_name: str,
        checkpoints_collection_name: str = "checkpoints",
        checkpoint_writes_collection_name: str = "checkpoint_writes",
    ) -> None:
        super().__init__()
        self.cluster = cluster
        self.bucket_name = bucket_name
        self.scope_name = scope_name
        self.bucket = self.cluster.bucket(bucket_name)
        self.scope = self.bucket.scope(scope_name)
        self.checkpoints_collection_name = checkpoints_collection_name
        self.checkpoint_writes_collection_name = checkpoint_writes_collection_name
        self.checkpoints_keyspace = documents.collection_keyspace(bucket_name, scope_name, checkpoints_collection_name)
        self.checkpoint_writes_keyspace = documents.collection_keyspace(
            bucket_name, scope_name, checkpoint_writes_collection_name
        )

    async def create_collections(self):
        """Create the saver's collections if they do not exist.

        If creating them fails, for example because the user lacks the Manage Scopes role, the
        saver continues when both collections already exist and raises
        ``MissingCollectionsError`` otherwise.
        """
        names = (self.checkpoints_collection_name, self.checkpoint_writes_collection_name)
        collection_manager = self.bucket.collections()
        try:
            for name in names:
                try:
                    await collection_manager.create_collection(self.scope_name, name)
                except CollectionAlreadyExistsException:
                    pass
        except CouchbaseException as error:
            missing = await self._missing_collections(names)
            if missing:
                raise connection.missing_collections_error(self.bucket_name, self.scope_name, missing) from error
            logger.debug("Could not create collections, but they exist; continuing: %s", error)

        self.checkpoints_collection = self.scope.collection(self.checkpoints_collection_name)
        self.checkpoint_writes_collection = self.scope.collection(self.checkpoint_writes_collection_name)

    async def _missing_collections(self, names):
        try:
            scopes = await self.bucket.collections().get_all_scopes()
        except CouchbaseException:
            # Users without collection-management rights may not list scopes; probe each collection.
            return [name for name in names if not await self._collection_exists(name)]
        return connection.missing_from_scopes(scopes, self.scope_name, names)

    async def _collection_exists(self, name: str) -> bool:
        try:
            await self.scope.collection(name).exists(
                connection.EXISTENCE_CHECK_KEY, ExistsOptions(timeout=connection.EXISTENCE_CHECK_TIMEOUT)
            )
        except CouchbaseException as error:
            if connection.is_missing_collection_error(error):
                return False
            raise
        return True

    def update_jwt_token(self, token: str) -> None:
        """Replace the JWT used by the cluster connection, for example before it expires.

        Existing connections re-authenticate with the new token. The library never fetches or
        refreshes tokens itself. Works for savers built with ``cb_jwt_token`` or from a cluster
        that uses ``JwtAuthenticator``; on other clusters the Couchbase SDK raises
        ``InvalidArgumentException``. This method is synchronous, like the SDK call it wraps.
        """
        self.cluster.set_authenticator(JwtAuthenticator(token))

    @classmethod
    @asynccontextmanager
    async def from_conn_info(
        cls,
        *,
        cb_conn_str: str,
        cb_username: str | None = None,
        cb_password: str | None = None,
        cb_jwt_token: str | None = None,
        bucket_name: str,
        scope_name: str,
        checkpoints_collection_name: str = "checkpoints",
        checkpoint_writes_collection_name: str = "checkpoint_writes",
    ) -> AsyncIterator["AsyncCouchbaseSaver"]:
        """Create a AsyncCouchbaseSaver from connection information.

        Cluster connection is created and closed automatically. Authenticate with either
        ``cb_username`` and ``cb_password``, or ``cb_jwt_token`` (Couchbase Server 8.5+).

        Args:
            cb_conn_str: Connection string for the Couchbase cluster
            cb_username: Username for the Couchbase cluster
            cb_password: Password for the Couchbase cluster
            cb_jwt_token: JWT to authenticate with instead of a username and password.
                Rotate it with ``update_jwt_token`` before it expires.
            bucket_name: Name of the bucket to use
            scope_name: Name of the scope within the bucket
            checkpoints_collection_name: Name of the collection to store checkpoints
            checkpoint_writes_collection_name: Name of the collection to store checkpoint writes

        Yields:
            AsyncCouchbaseSaver: An instance of the AsyncCouchbaseSaver

        Raises:
            ValueError: If neither or both credential types are given.
        """
        auth = connection.authenticator(cb_username, cb_password, cb_jwt_token)
        connection.warn_if_jwt_without_tls(cb_conn_str, cb_jwt_token)
        cluster = None
        try:
            options = ClusterOptions(auth)
            cluster = await ACluster.connect(cb_conn_str, options)

            bucket = cluster.bucket(bucket_name)
            await bucket.on_connect()

            saver = AsyncCouchbaseSaver(
                cluster,
                bucket_name,
                scope_name,
                checkpoints_collection_name,
                checkpoint_writes_collection_name,
            )

            await saver.create_collections()

            yield saver
        finally:
            if cluster:
                await cluster.close()

    @classmethod
    @asynccontextmanager
    async def from_cluster(
        cls,
        *,
        cluster: ACluster,
        bucket_name: str,
        scope_name: str,
        checkpoints_collection_name: str = "checkpoints",
        checkpoint_writes_collection_name: str = "checkpoint_writes",
    ) -> AsyncIterator["AsyncCouchbaseSaver"]:
        """Create a AsyncCouchbaseSaver from an existing cluster connection.

        This allows reusing an existing cluster connection rather than creating a new one.

        Args:
            cluster: An existing Couchbase Cluster connection
            bucket_name: Name of the bucket to use
            scope_name: Name of the scope within the bucket
            checkpoints_collection_name: Name of the collection to store checkpoints
            checkpoint_writes_collection_name: Name of the collection to store checkpoint writes

        Yields:
            AsyncCouchbaseSaver: An instance of the AsyncCouchbaseSaver
        """

        bucket = cluster.bucket(bucket_name)
        await bucket.on_connect()

        saver = AsyncCouchbaseSaver(
            cluster,
            bucket_name,
            scope_name,
            checkpoints_collection_name,
            checkpoint_writes_collection_name,
        )

        await saver.create_collections()

        yield saver

    def _query(self, statement: str, params: list):
        # Prepared (adhoc=False): the SDK prepares each statement once and then executes it by
        # name, so the server plans it once, and plan stability can capture its plan.
        return self.cluster.query(
            statement,
            QueryOptions(
                adhoc=False,
                positional_parameters=params,
                scan_consistency=QueryScanConsistency.REQUEST_PLUS,
            ),
        )

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """Get a checkpoint tuple from the database asynchronously.

        This method retrieves a checkpoint tuple from the Couchbase database based on the
        provided config. If the config contains a "checkpoint_id" key, the checkpoint with
        the matching thread ID and checkpoint ID is retrieved. Otherwise, the latest checkpoint
        for the given thread ID is retrieved.

        Args:
            config (RunnableConfig): The config to use for retrieving the checkpoint.

        Returns:
            Optional[CheckpointTuple]: The retrieved checkpoint tuple, or None if no matching checkpoint was found.
        """
        async for row in self._query(*documents.get_checkpoint_query(config, self.checkpoints_keyspace)):
            doc = row[self.checkpoints_collection_name]
            return documents.checkpoint_tuple_from_document(self.serde, doc, await self._pending_writes(doc))

        return None

    async def _pending_writes(self, checkpoint_doc):
        rows = self._query(*documents.pending_writes_query(checkpoint_doc, self.checkpoint_writes_keyspace))
        write_docs = [row.get(self.checkpoint_writes_collection_name, {}) async for row in rows]
        return documents.pending_writes_from_documents(self.serde, write_docs)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        """List checkpoints from the database asynchronously.

        This method retrieves a list of checkpoint tuples from the Couchbase database based
        on the provided config. The checkpoints are ordered by checkpoint ID in descending order (newest first).

        Args:
            config (Optional[RunnableConfig]): The config to use for listing the checkpoints.
            filter (Optional[Dict[str, Any]]): Additional filtering criteria for metadata. Defaults to None.
            before (Optional[RunnableConfig]): If provided, only checkpoints before the specified checkpoint ID are returned. Defaults to None.
            limit (Optional[int]): The maximum number of checkpoints to return. Defaults to None.

        Yields:
            AsyncIterator[CheckpointTuple]: An asynchronous iterator of checkpoint tuples.
        """
        rows = self._query(
            *documents.list_checkpoints_query(
                config,
                self.checkpoints_keyspace,
                filter=filter,
                before=before,
                limit=limit,
            )
        )
        docs = (row[self.checkpoints_collection_name] async for row in rows)
        async for doc in documents.aselect_documents(self.serde, docs, filter, limit):
            yield documents.checkpoint_tuple_from_document(self.serde, doc, await self._pending_writes(doc))

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Save a checkpoint to the database asynchronously.

        This method saves a checkpoint to the Couchbase database. The checkpoint is associated
        with the provided config and its parent config (if any).

        Args:
            config (RunnableConfig): The config to associate with the checkpoint.
            checkpoint (Checkpoint): The checkpoint to save.
            metadata (CheckpointMetadata): Additional metadata to save with the checkpoint.
            new_versions (ChannelVersions): New channel versions as of this write.

        Returns:
            RunnableConfig: Updated configuration after storing the checkpoint.
        """
        key, doc, next_config = documents.checkpoint_document(self.serde, config, checkpoint, metadata)

        # ensure bucket connected (idempotent)
        await self.bucket.on_connect()
        collection = self.bucket.scope(self.scope_name).collection(self.checkpoints_collection_name)
        await collection.upsert(key, doc, UpsertOptions(timeout=DEFAULT_TIMEOUT))
        return next_config

    async def adelete_thread(self, thread_id: str) -> None:
        """Delete every checkpoint and pending write of a thread, in all namespaces.

        Needs only the roles the saver already uses: ``query_select`` to find the documents and
        ``data_writer`` to remove them. Deleting a thread that doesn't exist does nothing.
        """
        checkpoints, writes = await self._collections()
        for keyspace, collection in (
            (self.checkpoints_keyspace, checkpoints),
            (self.checkpoint_writes_keyspace, writes),
        ):
            await self._remove(collection, await self._all(documents.thread_document_ids_query(thread_id, keyspace)))

    async def adelete_for_runs(self, run_ids: Sequence[str]) -> None:
        """Delete the checkpoints written by the given runs, with their pending writes.

        See ``CouchbaseSaver.delete_for_runs``.
        """
        run_ids = documents.thread_ids_argument(run_ids, "run_ids")
        if not run_ids:
            return
        checkpoints, writes = await self._collections()
        for ref in await self._all(documents.run_checkpoints_query(run_ids, self.checkpoints_keyspace)):
            write_keys = await self._all(
                documents.checkpoint_write_ids_query(
                    ref["thread_id"],
                    ref.get("checkpoint_ns", ""),
                    ref["checkpoint_id"],
                    self.checkpoint_writes_keyspace,
                )
            )
            await self._remove(writes, write_keys)
            await self._remove(checkpoints, [ref["id"]])

    async def acopy_thread(self, source_thread_id: str, target_thread_id: str) -> None:
        """Copy every checkpoint and pending write of a thread to another thread.

        See ``CouchbaseSaver.copy_thread``.
        """
        target = str(target_thread_id)
        checkpoints, writes = await self._collections()
        for keyspace, collection, copy in (
            (self.checkpoints_keyspace, checkpoints, documents.copied_checkpoint_document),
            (self.checkpoint_writes_keyspace, writes, documents.copied_write_document),
        ):
            for row in await self._all(documents.thread_documents_query(source_thread_id, keyspace)):
                key, doc = copy(row["doc"], target)
                await collection.upsert(key, doc, UpsertOptions(timeout=DEFAULT_TIMEOUT))

    async def aprune(self, thread_ids: Sequence[str], *, strategy: str = "keep_latest") -> None:
        """Prune checkpoints of the given threads.

        See ``CouchbaseSaver.prune``.
        """
        thread_ids = documents.thread_ids_argument(thread_ids, "thread_ids")
        if strategy not in documents.PRUNE_STRATEGIES:
            raise ValueError(f"Unknown prune strategy: {strategy!r}")
        checkpoints, writes = await self._collections()
        for thread_id in thread_ids:
            if strategy == "delete":
                await self.adelete_thread(thread_id)
                continue
            # Writes first: a checkpoint saved between the two reads then counts as the latest
            # and keeps its writes, instead of losing them.
            write_refs = await self._all(documents.thread_refs_query(thread_id, self.checkpoint_writes_keyspace))
            checkpoint_refs = await self._all(documents.thread_refs_query(thread_id, self.checkpoints_keyspace))
            checkpoint_keys, write_keys = documents.keep_latest_deletions(checkpoint_refs, write_refs)
            await self._remove(writes, write_keys)
            await self._remove(checkpoints, checkpoint_keys)

    async def _collections(self):
        """The checkpoint and write collections, resolved after connecting, as ``aput`` does.

        A saver constructed directly (not through ``from_conn_info``/``from_cluster``) never ran
        ``create_collections``, which is what sets the collection attributes.
        """
        await self.bucket.on_connect()
        scope = self.bucket.scope(self.scope_name)
        return (
            scope.collection(self.checkpoints_collection_name),
            scope.collection(self.checkpoint_writes_collection_name),
        )

    async def _all(self, query) -> list:
        return [row async for row in self._query(*query)]

    @staticmethod
    async def _remove(collection, keys) -> None:
        for key in keys:
            try:
                await collection.remove(key, RemoveOptions(timeout=DEFAULT_TIMEOUT))
            except DocumentNotFoundException:
                pass  # already gone, e.g. removed by a concurrent delete

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Store intermediate writes linked to a checkpoint asynchronously.

        This method saves intermediate writes associated with a checkpoint to the Couchbase database.

        Args:
            config (RunnableConfig): Configuration of the related checkpoint.
            writes (Sequence[Tuple[str, Any]]): List of writes to store, each as (channel, value) pair.
            task_id (str): Identifier for the task creating the writes.
            task_path (str): Path of the task creating the writes; orders pending writes.
        """
        await self.bucket.on_connect()
        collection = self.bucket.scope(self.scope_name).collection(self.checkpoint_writes_collection_name)

        for key, doc in documents.write_documents(self.serde, config, writes, task_id, task_path):
            await collection.upsert(key, doc, UpsertOptions(timeout=DEFAULT_TIMEOUT))
