"""Connection and collection setup shared by the sync and async savers. No I/O happens here."""
import warnings
from datetime import timedelta
from typing import Iterable, List, Optional, Union

from couchbase.auth import JwtAuthenticator, PasswordAuthenticator
from couchbase.exceptions import (
    AmbiguousTimeoutException,
    CollectionNotFoundException,
    ScopeNotFoundException,
    UnAmbiguousTimeoutException,
)

# Key looked up by the fallback existence check. The document does not need to exist: on an
# existing collection the lookup answers at once, whether or not the key is there.
EXISTENCE_CHECK_KEY = "__langgraph_checkpointer_collection_check__"
# On a missing collection the SDK retries until the timeout, so keep it short.
EXISTENCE_CHECK_TIMEOUT = timedelta(seconds=2)


def is_missing_collection_error(error: Exception) -> bool:
    """Whether a KV lookup failed because its collection does not exist.

    The SDK rarely raises CollectionNotFoundException for KV operations: it retries with the
    reason ``key_value_collection_outdated`` until the operation times out (an
    UnAmbiguousTimeoutException in SDK 4.7, an AmbiguousTimeoutException in 4.6).
    """
    if isinstance(error, (CollectionNotFoundException, ScopeNotFoundException)):
        return True
    if isinstance(error, (AmbiguousTimeoutException, UnAmbiguousTimeoutException)):
        retry_reasons = getattr(getattr(error, "error_context", None), "retry_reasons", None) or ()
        return "key_value_collection_outdated" in retry_reasons
    return False


class MissingCollectionsError(RuntimeError):
    """The saver could not create its collections and they do not already exist."""


def authenticator(
    cb_username: Optional[str],
    cb_password: Optional[str],
    cb_jwt_token: Optional[str],
) -> Union[PasswordAuthenticator, JwtAuthenticator]:
    """Build the authenticator for ``from_conn_info`` from exactly one credential type."""
    uses_password = cb_username is not None or cb_password is not None
    uses_jwt = cb_jwt_token is not None

    if uses_password and uses_jwt:
        raise ValueError("Pass either cb_username and cb_password, or cb_jwt_token, not both.")
    if cb_jwt_token is not None:
        return JwtAuthenticator(cb_jwt_token)
    if cb_username is None or cb_password is None:
        raise ValueError(
            "Pass cb_username and cb_password, or cb_jwt_token for JWT authentication "
            "(Couchbase Server 8.5+)."
        )
    return PasswordAuthenticator(cb_username, cb_password)


def warn_if_jwt_without_tls(cb_conn_str: str, cb_jwt_token: Optional[str]) -> None:
    """Warn when a JWT is used without TLS, which Couchbase Server 8.5 rejects for data access."""
    if cb_jwt_token is not None and not cb_conn_str.strip().lower().startswith("couchbases://"):
        warnings.warn(
            "cb_jwt_token is used with a non-TLS connection string. Couchbase Server accepts JWT "
            "login to the data service only over TLS, so connecting will likely fail with "
            "AuthenticationException. Use a couchbases:// connection string.",
            UserWarning,
            stacklevel=4,
        )


def missing_from_scopes(scopes: Iterable, scope_name: str, collection_names: Iterable[str]) -> List[str]:
    """The names in ``collection_names`` absent from ``scope_name`` in ``get_all_scopes()`` output."""
    existing = {
        collection.name
        for scope in scopes
        if scope.name == scope_name
        for collection in scope.collections
    }
    return [name for name in collection_names if name not in existing]


def missing_collections_error(
    bucket_name: str, scope_name: str, missing: Iterable[str]
) -> MissingCollectionsError:
    names = ", ".join(f"'{name}'" for name in missing)
    return MissingCollectionsError(
        f"Could not create collection(s) {names} in scope '{scope_name}' of bucket '{bucket_name}', "
        "and they do not exist. Create them ahead of time, or connect as a user with the "
        f"Manage Scopes role (scope_admin[{bucket_name}]) so the saver can create them."
    )
