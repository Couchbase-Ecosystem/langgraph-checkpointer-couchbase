import sys

if sys.version_info < (3, 11):
    raise ImportError(
        "langgraph-checkpointer-couchbase 2.2 and later require Python 3.11 or newer "
        f"(found {sys.version_info[0]}.{sys.version_info[1]}). Upgrade Python, or pin "
        "langgraph-checkpointer-couchbase<2.2 on Python 3.10 (<2 on Python 3.9 and older)."
    )

from ._connection import MissingCollectionsError
from .async_cb_saver import AsyncCouchbaseSaver
from .couchbase_saver import CouchbaseSaver

__all__ = ["CouchbaseSaver", "AsyncCouchbaseSaver", "MissingCollectionsError"]

# --- Package-level telemetry (non-blocking, fire-and-forget) ---
import langgraph_checkpointer_couchbase.telemetry  # noqa: F401, E402
