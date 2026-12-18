"""Upgrading an older index must not rewrite its file vectors while init holds the write lock.

Every ``file_vectors`` row carries an ~8 KB vector blob, so an UPDATE that touches every row
rewrites the whole table (85 MB of WAL for a real 9,655-row index) while ``_init_schema``
holds ``BEGIN IMMEDIATE``, and other openers give up after ``busy_timeout`` (#72). The
fixtures here log each row an UPDATE touches through a trigger, so the tests count rewrites
instead of timing them.
"""

from __future__ import annotations

import contextlib
import sqlite3
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from media_index import store as store_module
from media_index.store import MediaIndexStore, UnitRecord

SPACE = "m:1:single_vector:v1:mean"
OTHER_SPACE = "m2:single_vector:v1:mean"
ROWS = 40
DIM = 2048  # 8 KB blobs overflow a 4 KB page, as real vectors do


def _build_index(db: Path) -> None:
    """Index ``ROWS`` images in ``SPACE`` and one in ``OTHER_SPACE``; unit records name models."""
    store = MediaIndexStore(db)
    try:
        for i in range(ROWS + 1):
            path = str(db.parent / f"img{i:03d}.png")
            space, model_id = (SPACE, "m:1") if i < ROWS else (OTHER_SPACE, "m2")
            store.upsert_indexed_file(
                path=path,
                root_path=str(db.parent),
                size=1,
                mtime_ns=1,
                digest=f"sha-{i}",
                kind="image",
                width=4,
                height=4,
                layout_space_id=space,
                vector=np.full(DIM, i + 1, dtype=np.float32),
                units=[UnitRecord(unit_id=f"{path}#0", kind="image", unit_index=0)],
                model_id=model_id,
            )
    finally:
        store.close()


def _drop_model_id_column(db: Path) -> None:
    """Return the index to its schema before ``file_vectors`` recorded a model id."""
    with contextlib.closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("DROP INDEX idx_vectors_space_model")
        conn.execute("ALTER TABLE file_vectors DROP COLUMN model_id")


def _log_rewrites(db: Path) -> None:
    """Record every ``file_vectors`` row an UPDATE touches, whichever connection runs it."""
    with contextlib.closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE rewrite_log (path TEXT NOT NULL)")
        conn.execute(
            "CREATE TRIGGER log_rewrites AFTER UPDATE ON file_vectors "
            "BEGIN INSERT INTO rewrite_log VALUES (new.path); END"
        )


def _rewrites(db: Path) -> int:
    with contextlib.closing(sqlite3.connect(db)) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM rewrite_log").fetchone()[0])


def _models(db: Path) -> dict[str | None, int]:
    with contextlib.closing(sqlite3.connect(db)) as conn:
        rows = conn.execute("SELECT model_id, COUNT(*) FROM file_vectors GROUP BY model_id")
        return {model_id: int(n) for model_id, n in rows}


def _pending_backfill(db: Path) -> str | None:
    with contextlib.closing(sqlite3.connect(db)) as conn:
        row = conn.execute(
            "SELECT value FROM store_meta WHERE key = 'file_vectors_model_id_backfill'"
        ).fetchone()
        return None if row is None else str(row[0])


@pytest.fixture
def legacy_db(tmp_path: Path) -> Path:
    db = tmp_path / "legacy.db"
    _build_index(db)
    _drop_model_id_column(db)
    _log_rewrites(db)
    return db


def test_model_id_upgrade_rewrites_one_row_per_space_inside_init(
    legacy_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Init fills one row of each space, so the space names its model before the rest is filled."""
    monkeypatch.setattr(
        MediaIndexStore, "_finish_model_id_backfill", lambda self: None, raising=False
    )
    store = MediaIndexStore(legacy_db)
    try:
        assert _rewrites(legacy_db) == 2
        assert store.layout_space_model_id(SPACE) == "m:1"
        assert store.layout_space_model_id(OTHER_SPACE) == "m2"
    finally:
        store.close()
    assert _models(legacy_db) == {"m:1": 1, "m2": 1, None: ROWS - 1}
    assert _pending_backfill(legacy_db) is not None


def test_model_id_backfill_commits_in_bounded_chunks(
    legacy_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After init, each write transaction fills a bounded chunk and leaves the lock free."""
    chunk = 8
    monkeypatch.setattr(store_module, "_MODEL_ID_BACKFILL_CHUNK_ROWS", chunk)
    fill_chunk: Callable[[MediaIndexStore], bool] = MediaIndexStore._fill_model_id_chunk
    per_chunk: list[int] = []

    def fill_and_check(self: MediaIndexStore) -> bool:
        before = _rewrites(legacy_db)
        more = fill_chunk(self)
        per_chunk.append(_rewrites(legacy_db) - before)
        # Another writer takes the lock at once between chunks.
        with contextlib.closing(sqlite3.connect(legacy_db, timeout=0)) as other:
            other.execute("BEGIN IMMEDIATE")
            other.execute("COMMIT")
        return more

    monkeypatch.setattr(MediaIndexStore, "_fill_model_id_chunk", fill_and_check)
    MediaIndexStore(legacy_db).close()

    assert max(per_chunk) == chunk
    assert sum(per_chunk) == ROWS - 1  # init filled one row of each space
    assert _models(legacy_db) == {"m:1": ROWS, "m2": 1}
    assert _pending_backfill(legacy_db) is None


def test_model_id_backfill_resumes_and_tolerates_concurrent_openers(
    legacy_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two stores filling in turn never double-apply; an interrupted backfill resumes on open."""
    chunk = 8
    monkeypatch.setattr(store_module, "_MODEL_ID_BACKFILL_CHUNK_ROWS", chunk)
    finish = MediaIndexStore._finish_model_id_backfill
    monkeypatch.setattr(MediaIndexStore, "_finish_model_id_backfill", lambda self: None)
    first, second = MediaIndexStore(legacy_db), MediaIndexStore(legacy_db)
    try:
        # Spaces drain in sorted order: "m2:..." first, whose one row init already filled.
        assert first._fill_model_id_chunk()
        for store in (second, first, second):
            assert store._fill_model_id_chunk()
        filled = 1 + 3 * chunk
        assert _models(legacy_db) == {"m:1": filled, "m2": 1, None: ROWS - filled}
    finally:
        first.close()
        second.close()
    assert _rewrites(legacy_db) == filled + 1  # m2's row

    monkeypatch.setattr(MediaIndexStore, "_finish_model_id_backfill", finish)
    MediaIndexStore(legacy_db).close()
    assert _rewrites(legacy_db) == ROWS + 1  # each row once, none twice
    assert _models(legacy_db) == {"m:1": ROWS, "m2": 1}
    assert _pending_backfill(legacy_db) is None


def test_an_upgraded_index_opens_without_a_second_write_transaction(
    legacy_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once the backfill is done, opening takes the write lock for init alone."""
    MediaIndexStore(legacy_db).close()

    def no_pending_work(self: MediaIndexStore) -> bool:
        raise AssertionError("opened a write transaction with no backfill pending")

    monkeypatch.setattr(MediaIndexStore, "_fill_model_id_chunk", no_pending_work)
    MediaIndexStore(legacy_db).close()


def _drop_alpha_marks(db: Path) -> None:
    """Return the index to its schema before images awaited a transparency check."""
    with contextlib.closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("DROP TABLE IF EXISTS alpha_unchecked_vectors")
        conn.execute("DROP INDEX IF EXISTS idx_vectors_alpha_unchecked")
        cols = {str(row[1]) for row in conn.execute("PRAGMA table_info(file_vectors)")}
        if "alpha_unchecked" in cols:
            conn.execute("ALTER TABLE file_vectors DROP COLUMN alpha_unchecked")


def _alpha_marks(db: Path) -> set[str]:
    with contextlib.closing(sqlite3.connect(db)) as conn:
        return {
            Path(path).name for (path,) in conn.execute("SELECT path FROM alpha_unchecked_vectors")
        }


def _index_names(db: Path) -> set[str]:
    with contextlib.closing(sqlite3.connect(db)) as conn:
        return {str(name) for (name,) in conn.execute("SELECT name FROM sqlite_master")}


@pytest.fixture
def pre_alpha_db(tmp_path: Path) -> Path:
    db = tmp_path / "pre-alpha.db"
    _build_index(db)
    _drop_alpha_marks(db)
    _log_rewrites(db)
    return db


def test_alpha_upgrade_marks_images_without_rewriting_their_rows(pre_alpha_db: Path) -> None:
    """Images indexed before compositing are marked in a side table, not on their rows."""
    store = MediaIndexStore(pre_alpha_db)
    try:
        assert _rewrites(pre_alpha_db) == 0
        expected = {str(pre_alpha_db.parent / f"img{i:03d}.png") for i in range(ROWS)}
        assert store.get_alpha_unchecked_paths(SPACE) == expected
        # Clearing a verified-opaque image drops its mark and leaves its row alone too.
        assert store.clear_alpha_unchecked(SPACE, [(min(expected), 1, 1)]) == 1
        assert store.clear_alpha_unchecked(SPACE, [(max(expected), 2, 1)]) == 0  # changed size
        assert store.get_alpha_unchecked_paths(SPACE) == expected - {min(expected)}
        assert _rewrites(pre_alpha_db) == 0
    finally:
        store.close()
    reopened = MediaIndexStore(pre_alpha_db)  # the marking runs once
    try:
        assert len(reopened.get_alpha_unchecked_paths(SPACE)) == ROWS - 1
    finally:
        reopened.close()


def test_alpha_upgrade_carries_column_marks_into_the_side_table(tmp_path: Path) -> None:
    """An index whose rows carry the old ``alpha_unchecked`` column keeps exactly its marks."""
    db = tmp_path / "column-era.db"
    _build_index(db)
    _drop_alpha_marks(db)
    with contextlib.closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(
            "ALTER TABLE file_vectors ADD COLUMN alpha_unchecked INTEGER NOT NULL DEFAULT 0"
        )
        conn.execute(
            "UPDATE file_vectors SET alpha_unchecked = 1 "
            "WHERE path LIKE '%img00_.png' OR layout_space_id = ?",
            (OTHER_SPACE,),
        )
        conn.execute(
            "CREATE INDEX idx_vectors_alpha_unchecked "
            "ON file_vectors(layout_space_id, path) WHERE alpha_unchecked = 1"
        )
    _log_rewrites(db)

    store = MediaIndexStore(db)
    try:
        assert _rewrites(db) == 0
        assert _alpha_marks(db) == {f"img00{i}.png" for i in range(10)} | {f"img{ROWS:03d}.png"}
        assert "idx_vectors_alpha_unchecked" not in _index_names(db)
    finally:
        store.close()


def test_alpha_marks_leave_with_their_vectors(pre_alpha_db: Path) -> None:
    """A mark goes when its vector row goes, whether the file changes or its folder is removed."""
    store = MediaIndexStore(pre_alpha_db)
    try:
        # A changed file indexed into another space drops its vectors in the others.
        store.upsert_indexed_file(
            path=str(pre_alpha_db.parent / "img000.png"),
            root_path=str(pre_alpha_db.parent),
            size=2,
            mtime_ns=2,
            digest="sha-changed",
            kind="image",
            width=4,
            height=4,
            layout_space_id=OTHER_SPACE,
            vector=np.ones(DIM, dtype=np.float32),
            model_id="m2",
        )
        assert len(_alpha_marks(pre_alpha_db)) == ROWS
        assert "img000.png" not in _alpha_marks(pre_alpha_db)
        assert store._conn.execute("PRAGMA foreign_key_check").fetchall() == []
        store.remove_folder(str(pre_alpha_db.parent))
        assert _alpha_marks(pre_alpha_db) == set()
    finally:
        store.close()
