"""The package refuses to import on Python versions older than 3.11."""

import importlib
import sys

import pytest

import langgraph_checkpointer_couchbase


@pytest.mark.parametrize(
    "version, pin",
    [((3, 10, 14, "final", 0), "<2.2 on Python 3.10"), ((3, 9, 18, "final", 0), "<2 on Python 3.9")],
)
def test_import_fails_with_clear_error_on_old_python(monkeypatch, version, pin):
    monkeypatch.setattr(sys, "version_info", version)
    with pytest.raises(ImportError, match="require Python 3.11 or newer") as excinfo:
        importlib.reload(langgraph_checkpointer_couchbase)
    assert pin in str(excinfo.value)


def test_import_succeeds_on_supported_python():
    importlib.reload(langgraph_checkpointer_couchbase)
    assert langgraph_checkpointer_couchbase.CouchbaseSaver
