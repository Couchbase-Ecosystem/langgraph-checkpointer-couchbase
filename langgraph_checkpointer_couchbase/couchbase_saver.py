import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import timedelta
from typing import Any

from couchbase.auth import JwtAuthenticator
from couchbase.bucket import Bucket
from couchbase.cluster import Cluster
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


class CouchbaseSaver(BaseCheckpointSaver):
    """A checkpoint saver that stores checkpoints in a Couchbase database.

    Initliaztion should be done using from_conn_info or from_cluster.
    """

    cluster: Cluster
    bucket: Bucket

    def __init__(
        self,
        cluster: Cluster,
        bucket_name: str,
        scope_name: str,
        checkpoints_collection_name: str,
        checkpoint_writes_collection_name: str,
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

        self.create_collections()

    @classmethod
    @contextmanager
    def from_conn_info(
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
    ) -> Iterator["CouchbaseSaver"]:
        """Create a CouchbaseSaver from connection information.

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
            CouchbaseSaver: An instance of the CouchbaseSaver

        Raises:
            ValueError: If neither or both credential types are given.
        """
        auth = connection.authenticator(cb_username, cb_password, cb_jwt_token)
        connection.warn_if_jwt_without_tls(cb_conn_str, cb_jwt_token)
        cluster = None
        try:
            options = ClusterOptions(auth)
            cluster = Cluster(cb_conn_str, options)
            cluster.wait_until_ready(DEFAULT_TIMEOUT)

            saver = CouchbaseSaver(
                cluster, bucket_name, scope_name, checkpoints_collection_name, checkpoint_writes_collection_name
            )

            yield saver
        finally:
            if cluster:
                cluster.close()

    @classmethod
    @contextmanager
    def from_cluster(
        cls,
        *,
        cluster: Cluster,
        bucket_name: str,
        scope_name: str,
        checkpoints_collection_name: str = "checkpoints",
        checkpoint_writes_collection_name: str = "checkpoint_writes",
    ) -> Iterator["CouchbaseSaver"]:
        """Create a CouchbaseSaver from an existing cluster connection.

        This allows reusing an existing cluster connection rather than creating a new one.

        Args:
            cluster: An existing Couchbase Cluster connection
            bucket_name: Name of the bucket to use
            scope_name: Name of the scope within the bucket

        Yields:
            CouchbaseSaver: An instance of the CouchbaseSaver
        """

        saver = CouchbaseSaver(
            cluster, bucket_name, scope_name, checkpoints_collection_name, checkpoint_writes_collection_name
        )

        yield saver

    def create_collections(self):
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
                    collection_manager.create_collection(self.scope_name, name)
                except CollectionAlreadyExistsException:
                    pass
        except CouchbaseException as error:
            missing = self._missing_collections(names)
            if missing:
                raise connection.missing_collections_error(self.bucket_name, self.scope_name, missing) from error
            logger.debug("Could not create collections, but they exist; continuing: %s", error)

        self.checkpoints_collection = self.scope.collection(self.checkpoints_collection_name)
        self.checkpoint_writes_collection = self.scope.collection(self.checkpoint_writes_collection_name)

    def _missing_collections(self, names):
        try:
            scopes = self.bucket.collections().get_all_scopes()
        except CouchbaseException:
            # Users without collection-management rights may not list scopes; probe each collection.
            return [name for name in names if not self._collection_exists(name)]
        return connection.missing_from_scopes(scopes, self.scope_name, names)

    def _collection_exists(self, name: str) -> bool:
        try:
            self.scope.collection(name).exists(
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
        ``InvalidArgumentException``.
        """
        self.cluster.set_authenticator(JwtAuthenticator(token))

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

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """Get a checkpoint tuple from the database.

        This method retrieves a checkpoint tuple from the Couchbase database based on the
        provided config. If the config contains a "checkpoint_id" key, the checkpoint with
        the matching thread ID and checkpoint ID is retrieved. Otherwise, the latest checkpoint
        for the given thread ID is retrieved.

        Args:
            config (RunnableConfig): The config to use for retrieving the checkpoint.

        Returns:
            Optional[CheckpointTuple]: The retrieved checkpoint tuple, or None if no matching checkpoint was found.
        """
        for row in self._query(*documents.get_checkpoint_query(config, self.checkpoints_keyspace)):
            doc = row[self.checkpoints_collection_name]
            return documents.checkpoint_tuple_from_document(self.serde, doc, self._pending_writes(doc))

        return None

    def _pending_writes(self, checkpoint_doc):
        rows = self._query(*documents.pending_writes_query(checkpoint_doc, self.checkpoint_writes_keyspace))
        return documents.pending_writes_from_documents(
            self.serde, (row.get(self.checkpoint_writes_collection_name, {}) for row in rows)
        )

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        """List checkpoints from the database.

        This method retrieves a list of checkpoint tuples from the Couchbase database based
        on the provided config. The checkpoints are ordered by checkpoint ID in descending order (newest first).

        Args:
            config (RunnableConfig): The config to use for listing the checkpoints.
            filter (Optional[Dict[str, Any]]): Additional filtering criteria for metadata. Defaults to None.
            before (Optional[RunnableConfig]): If provided, only checkpoints before the specified checkpoint ID are returned. Defaults to None.
            limit (Optional[int]): The maximum number of checkpoints to return. Defaults to None.

        Yields:
            Iterator[CheckpointTuple]: An iterator of checkpoint tuples.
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
        docs = (row[self.checkpoints_collection_name] for row in rows)
        for doc in documents.select_documents(self.serde, docs, filter, limit):
            yield documents.checkpoint_tuple_from_document(self.serde, doc, self._pending_writes(doc))

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Save a checkpoint to the database.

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
        self.checkpoints_collection.upsert(key, doc, UpsertOptions(timeout=DEFAULT_TIMEOUT))
        return next_config

    def delete_thread(self, thread_id: str) -> None:
        """Delete every checkpoint and pending write of a thread, in all namespaces.

        Needs only the roles the saver already uses: ``query_select`` to find the documents and
        ``data_writer`` to remove them. Deleting a thread that doesn't exist does nothing.
        """
        for keyspace, collection in (
            (self.checkpoints_keyspace, self.checkpoints_collection),
            (self.checkpoint_writes_keyspace, self.checkpoint_writes_collection),
        ):
            self._remove(collection, list(self._query(*documents.thread_document_ids_query(thread_id, keyspace))))

    def delete_for_runs(self, run_ids: Sequence[str]) -> None:
        """Delete the checkpoints written by the given runs, with their pending writes.

        A checkpoint belongs to a run when its metadata has that ``run_id`` (LangGraph's server
        sets it; otherwise pass it in ``config["metadata"]``). Checkpoints written before 2.2.0
        don't record ``run_id`` in a form the query can see, so they are not deleted. The lookup
        scans the recommended thread index; no other index is needed.
        """
        run_ids = documents.thread_ids_argument(run_ids, "run_ids")
        if not run_ids:
            return
        refs = list(self._query(*documents.run_checkpoints_query(run_ids, self.checkpoints_keyspace)))
        for ref in refs:
            write_keys = list(
                self._query(
                    *documents.checkpoint_write_ids_query(
                        ref["thread_id"],
                        ref.get("checkpoint_ns", ""),
                        ref["checkpoint_id"],
                        self.checkpoint_writes_keyspace,
                    )
                )
            )
            self._remove(self.checkpoint_writes_collection, write_keys)
            self._remove(self.checkpoints_collection, [ref["id"]])

    def copy_thread(self, source_thread_id: str, target_thread_id: str) -> None:
        """Copy every checkpoint and pending write of a thread, in all namespaces, to another thread.

        Checkpoint ids and parent links are kept, so the copy has the source's full history.
        Documents the target thread already has with the same ids are overwritten. Copying a
        thread that doesn't exist does nothing.
        """
        target = str(target_thread_id)
        for keyspace, collection, copy in (
            (self.checkpoints_keyspace, self.checkpoints_collection, documents.copied_checkpoint_document),
            (self.checkpoint_writes_keyspace, self.checkpoint_writes_collection, documents.copied_write_document),
        ):
            rows = list(self._query(*documents.thread_documents_query(source_thread_id, keyspace)))
            for row in rows:
                key, doc = copy(row["doc"], target)
                collection.upsert(key, doc, UpsertOptions(timeout=DEFAULT_TIMEOUT))

    def prune(self, thread_ids: Sequence[str], *, strategy: str = "keep_latest") -> None:
        """Prune checkpoints of the given threads.

        ``"keep_latest"`` keeps the latest checkpoint of each namespace (the one ``get_tuple``
        loads) with its pending writes, and deletes the rest. A kept checkpoint's
        ``parent_config`` then names a deleted checkpoint. ``"delete"`` deletes the threads, as
        ``delete_thread`` does. Not safe for graphs that use LangGraph's beta ``DeltaChannel``,
        which rebuilds values from older checkpoints. Interrupted, a prune leaves the thread
        partly pruned; running it again finishes it.

        Raises:
            TypeError: If ``thread_ids`` is a single string.
            ValueError: If ``strategy`` is unknown.
        """
        thread_ids = documents.thread_ids_argument(thread_ids, "thread_ids")
        if strategy not in documents.PRUNE_STRATEGIES:
            raise ValueError(f"Unknown prune strategy: {strategy!r}")
        for thread_id in thread_ids:
            if strategy == "delete":
                self.delete_thread(thread_id)
                continue
            # Writes first: a checkpoint saved between the two reads then counts as the latest
            # and keeps its writes, instead of losing them.
            write_refs = list(self._query(*documents.thread_refs_query(thread_id, self.checkpoint_writes_keyspace)))
            checkpoint_refs = list(self._query(*documents.thread_refs_query(thread_id, self.checkpoints_keyspace)))
            checkpoint_keys, write_keys = documents.keep_latest_deletions(checkpoint_refs, write_refs)
            self._remove(self.checkpoint_writes_collection, write_keys)
            self._remove(self.checkpoints_collection, checkpoint_keys)

    @staticmethod
    def _remove(collection, keys) -> None:
        for key in keys:
            try:
                collection.remove(key, RemoveOptions(timeout=DEFAULT_TIMEOUT))
            except DocumentNotFoundException:
                pass  # already gone, e.g. removed by a concurrent delete

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Store intermediate writes linked to a checkpoint.

        This method saves intermediate writes associated with a checkpoint to the Couchbase database.

        Args:
            config (RunnableConfig): Configuration of the related checkpoint.
            writes (Sequence[Tuple[str, Any]]): List of writes to store, each as (channel, value) pair.
            task_id (str): Identifier for the task creating the writes.
            task_path (str): Path of the task creating the writes; orders pending writes.
        """
        for key, doc in documents.write_documents(self.serde, config, writes, task_id, task_path):
            self.checkpoint_writes_collection.upsert(key, doc, UpsertOptions(timeout=DEFAULT_TIMEOUT))
