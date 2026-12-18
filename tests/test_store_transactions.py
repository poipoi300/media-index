"""Store write helpers own their transactions and never end a caller's (issue #20)."""

from __future__ import annotations

import inspect
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from media_index.store import (
    IndexedFileWrite,
    MediaIndexStore,
    ThroughputRate,
    ThroughputRateDelta,
    UnitRecord,
)

_VEC = np.ones(4, dtype=np.float32)
_FILE: dict[str, Any] = {
    "path": "/notes/a.md",
    "root_path": "/notes",
    "size": 1,
    "mtime_ns": 1,
    "digest": "d",
    "kind": "document",
    "width": None,
    "height": None,
    "layout_space_id": "space",
    "vector": _VEC,
}

# Every store helper that begins and ends a write transaction of its own.
WRITE_HELPERS: dict[str, Callable[[MediaIndexStore], object]] = {
    "upsert_folder": lambda s: s.upsert_folder("/notes"),
    "remove_folder": lambda s: s.remove_folder("/notes"),
    "record_file_failure": lambda s: s.record_file_failure(
        path="/notes/a.md",
        root_path="/notes",
        size=1,
        mtime_ns=1,
        layout_space_id="space",
        error="unreadable",
    ),
    "upsert_indexed_file": lambda s: s.upsert_indexed_file(**_FILE),
    "upsert_indexed_files_batch": lambda s: s.upsert_indexed_files_batch(
        [IndexedFileWrite(**_FILE)]
    ),
    "write_cutoff": lambda s: s.write_cutoff(),
    "prune_older": lambda s: s.prune_older("files", "/notes", ["/notes/a.md"], 1e18),
    "put_layout": lambda s: s.put_layout(
        "key",
        method="pca",
        weights_json="{}",
        params_json="{}",
        digest="d",
        paths=["/notes/a.md"],
        coords=np.zeros((1, 2), dtype=np.float32),
        scale=1.0,
        seconds=0.1,
        generation=s.vector_generation(),
    ),
    "put_ephemeral_vector": lambda s: s.put_ephemeral_vector(
        digest="d", layout_space_id="space", vector=_VEC
    ),
    "put_ephemeral_vectors": lambda s: s.put_ephemeral_vectors([("d", "space", _VEC, 1)]),
    "upsert_v2_variant": lambda s: s.upsert_v2_variant(
        sha256="d",
        layout_space_id="space",
        extraction_key="ext",
        vector=_VEC,
        units=[UnitRecord(unit_id="d#u0", kind="text", unit_index=0, text="t", vector=_VEC)],
    ),
    "upsert_throughput_rates": lambda s: s.upsert_throughput_rates(
        [ThroughputRate("pipe", "cpu", "document", 1.0, 1.0)]
    ),
    "merge_throughput_rates": lambda s: s.merge_throughput_rates(
        [
            ThroughputRateDelta(
                "pipe", "cpu", "document", bps_init=1.0, bps_decay=0.5, bps_num=0.5, sample_files=1
            )
        ]
    ),
    "clear_alpha_unchecked": lambda s: s.clear_alpha_unchecked("space", [("/a.png", 1, 1)]),
}


def test_every_store_method_that_owns_a_transaction_is_checked_here() -> None:
    owns_a_transaction = {
        name
        for name, method in inspect.getmembers(MediaIndexStore, inspect.isfunction)
        if any(
            marker in inspect.getsource(method)
            for marker in ("with self._conn:", "self._write_transaction()", "BEGIN IMMEDIATE")
        )
    }
    # Construction opens the connection, so no caller transaction can exist yet.
    owns_a_transaction -= {
        "_init_schema",
        "_decide_model_id_spaces",
        "_evict_image_caches_chunk",
        "_fill_model_id_chunk",
        "_fill_unit_count_chunk",
        "_mark_alpha_unchecked_chunk",
        "_repool_video_chunk",
        "_write_transaction",
    }
    assert owns_a_transaction <= WRITE_HELPERS.keys()


def _store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, journal: str) -> MediaIndexStore:
    if journal == "delete":
        # Where WAL is unavailable, the store keeps the rollback journal.
        monkeypatch.setattr(MediaIndexStore, "_enable_wal_with_retry", lambda self: None)
    store = MediaIndexStore(tmp_path / "index.db")
    assert store._conn.execute("PRAGMA journal_mode").fetchone()[0] == journal
    return store


def _dump(db: Path) -> list[str]:
    """The committed database, read on a connection of its own."""
    conn = sqlite3.connect(db)
    try:
        return list(conn.iterdump())
    finally:
        conn.close()


@pytest.mark.parametrize("journal", ["wal", "delete"])
@pytest.mark.parametrize("opened", ["explicit-write", "implicit-write", "explicit-read"])
@pytest.mark.parametrize("helper", sorted(WRITE_HELPERS))
def test_a_write_helper_refuses_a_callers_open_transaction_and_leaves_it_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, journal: str, opened: str, helper: str
) -> None:
    store = _store(tmp_path, monkeypatch, journal)
    conn = store._conn
    try:
        committed = _dump(store.db_path)
        if opened.startswith("explicit"):
            conn.execute("BEGIN")
        if opened.endswith("write"):
            # Legacy isolation opens a transaction implicitly before this write.
            conn.execute("INSERT INTO store_meta(key, value) VALUES ('caller', 'pending')")
        else:
            conn.execute("SELECT COUNT(*) FROM files").fetchone()
        assert conn.in_transaction

        with pytest.raises(RuntimeError, match="inside an open transaction"):
            WRITE_HELPERS[helper](store)

        # The caller's transaction is still open and still the caller's to end.
        assert conn.in_transaction
        assert _dump(store.db_path) == committed
        conn.rollback()
        assert _dump(store.db_path) == committed
        assert conn.execute("SELECT 1 FROM store_meta WHERE key = 'caller'").fetchone() is None

        # Outside a transaction, the helper runs and commits its own.
        WRITE_HELPERS[helper](store)
        assert not conn.in_transaction
    finally:
        store.close()


# Helpers that write nothing for empty input still refuse, so misuse fails on every call.
EMPTY_INPUT: dict[str, Callable[[MediaIndexStore], object]] = {
    "upsert_indexed_files_batch": lambda s: s.upsert_indexed_files_batch([]),
    "put_ephemeral_vectors": lambda s: s.put_ephemeral_vectors([]),
    "upsert_throughput_rates": lambda s: s.upsert_throughput_rates([]),
    "merge_throughput_rates": lambda s: s.merge_throughput_rates([]),
    "upsert_v2_variant": lambda s: s.upsert_v2_variant(
        sha256="d", layout_space_id="space", extraction_key="ext", vector=_VEC, units=[]
    ),
    "clear_alpha_unchecked": lambda s: s.clear_alpha_unchecked("space", []),
}


@pytest.mark.parametrize("helper", sorted(EMPTY_INPUT))
def test_a_write_helper_refuses_an_open_transaction_whatever_its_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, helper: str
) -> None:
    store = _store(tmp_path, monkeypatch, "wal")
    try:
        store._conn.execute("BEGIN")
        with pytest.raises(RuntimeError, match="inside an open transaction"):
            EMPTY_INPUT[helper](store)
        assert store._conn.in_transaction
        store._conn.rollback()
    finally:
        store.close()


def test_a_read_view_reads_one_committed_snapshot_and_writes_nothing(tmp_path: Path) -> None:
    """#96: a read view, for reads off the event loop, sees neither a write the store's own
    connection has open nor one committed after its first read, and cannot write."""
    store = MediaIndexStore(tmp_path / "index.db")

    def pending(s: MediaIndexStore) -> bool:
        return s._conn.execute("SELECT 1 FROM store_meta WHERE key = 'p'").fetchone() is not None

    try:
        store.upsert_folder("/before")
        with store.read_view() as view:
            assert view.get_folder_config("/before") is not None
            store._conn.execute("INSERT INTO store_meta(key, value) VALUES ('p', '1')")
            assert store._conn.in_transaction and pending(store)
            assert not pending(view)
            store._conn.commit()
            store.upsert_folder("/after")
            assert not pending(view) and view.get_folder_config("/after") is None
            with pytest.raises(RuntimeError, match="inside an open transaction"):
                view.upsert_folder("/x")
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                view._conn.execute("INSERT INTO store_meta(key, value) VALUES ('x', '1')")
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            view._conn.execute("SELECT 1")
        with store.read_view() as fresh:
            assert pending(fresh) and fresh.get_folder_config("/after") is not None
            assert fresh.get_folder_config("/x") is None
    finally:
        store.close()
