"""Upgrading an older index must not rewrite its file vectors while init holds the write lock.

Every ``file_vectors`` row carries an ~8 KB vector blob, so an UPDATE that touches every row
rewrites the whole table (85 MB of WAL for a real 9,655-row index) while ``_init_schema``
holds ``BEGIN IMMEDIATE``, and other openers give up after ``busy_timeout`` (#72). The
fixtures here log each row an UPDATE touches through a trigger, so the tests count rewrites
instead of timing them.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import signal
import sqlite3
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from media_index import store as store_module
from media_index.store import MediaIndexStore, UnitRecord

SPACE = "m:1:single_vector:v1:mean"
OTHER_SPACE = "m2:single_vector:v1:mean"
ROWS = 40
DIM = 2048  # 8 KB blobs overflow a 4 KB page, as real vectors do


def _build_index(db: Path, rows: int = ROWS) -> None:
    """Index ``rows`` images in ``SPACE`` and one in ``OTHER_SPACE``; unit records name models."""
    store = MediaIndexStore(db)
    try:
        for i in range(rows + 1):
            path = str(db.parent / f"img{i:03d}.png")
            space, model_id = (SPACE, "m:1") if i < rows else (OTHER_SPACE, "m2")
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


def test_model_id_upgrade_defers_the_decision_past_init(
    legacy_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Init rewrites no row and leaves the spaces to decide; deciding rewrites none either."""
    monkeypatch.setattr(MediaIndexStore, "_finish_backfills", lambda self: None)
    store = MediaIndexStore(legacy_db)
    try:
        assert _rewrites(legacy_db) == 0
        assert "file_vectors_model_id_decide" in _meta(legacy_db)
        assert _pending_backfill(legacy_db) is None
        assert store._fill_model_id_chunk()
        assert _rewrites(legacy_db) == 0
        assert "file_vectors_model_id_decide" not in _meta(legacy_db)
        assert _pending_backfill(legacy_db) == json.dumps(
            {SPACE: "m:1", OTHER_SPACE: "m2"}, sort_keys=True
        )
    finally:
        store.close()


def _record_locked_reads(monkeypatch: pytest.MonkeyPatch) -> dict[str, set[str]]:
    """Collect the tables a store reads while its connection holds a transaction, each with
    the columns read, from init through its post-init backfills. The authorizer runs as each
    statement is prepared; a statement that reads no column, such as ``SELECT 1 FROM t``,
    reports the empty name."""
    tables: defaultdict[str, set[str]] = defaultdict(set)
    init = MediaIndexStore._init_schema

    def recording_init(self: MediaIndexStore) -> None:
        conn = self._conn

        def authorize(action: int, arg1: str | None, arg2: str | None, *_: str | None) -> int:
            if action == sqlite3.SQLITE_READ and arg1 and conn.in_transaction:
                tables[arg1].add(arg2 or "")
            return sqlite3.SQLITE_OK

        conn.set_authorizer(authorize)
        init(self)

    monkeypatch.setattr(MediaIndexStore, "_init_schema", recording_init)
    return tables


def test_model_id_upgrade_reads_unit_records_without_the_write_lock(
    legacy_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deciding which spaces to fill reads every unit record, so it runs outside any write
    transaction: neither init nor a fill chunk reads unit_vectors while holding the lock."""
    with monkeypatch.context() as patch:
        locked_reads = _record_locked_reads(patch)
        MediaIndexStore(legacy_db).close()
    assert "file_vectors" in locked_reads  # the recorder is wired
    assert "unit_vectors" not in locked_reads
    assert _models(legacy_db) == {"m:1": ROWS, "m2": 1}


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

    assert per_chunk[0] == 0  # deciding the spaces rewrites nothing
    assert max(per_chunk) == chunk
    assert sum(per_chunk) == ROWS + 1
    assert _models(legacy_db) == {"m:1": ROWS, "m2": 1}
    assert _pending_backfill(legacy_db) is None


def test_a_model_id_fill_chunk_rewrites_at_most_64_file_vectors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under load, rewriting 256 file vectors of 8 KB took 1.9-11 s under the write lock
    (#93). A chunk rewrites at most 64, and a space whose rows are an exact multiple of the
    chunk still ends with every row filled."""
    rows = 2 * 64
    db = tmp_path / "legacy.db"
    _build_index(db, rows)
    _drop_model_id_column(db)
    _log_rewrites(db)
    fill_chunk: Callable[[MediaIndexStore], bool] = MediaIndexStore._fill_model_id_chunk
    per_chunk: list[int] = []

    def fill_and_count(self: MediaIndexStore) -> bool:
        before = _rewrites(db)
        more = fill_chunk(self)
        per_chunk.append(_rewrites(db) - before)
        return more

    monkeypatch.setattr(MediaIndexStore, "_fill_model_id_chunk", fill_and_count)
    MediaIndexStore(db).close()

    assert max(per_chunk) == 64
    assert _rewrites(db) == rows + 1  # each row once
    assert _models(db) == {"m:1": rows, "m2": 1}
    assert _pending_backfill(db) is None


def test_model_id_backfill_resumes_and_tolerates_concurrent_openers(
    legacy_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two stores filling in turn never double-apply; an interrupted backfill resumes on open."""
    chunk = 8
    monkeypatch.setattr(store_module, "_MODEL_ID_BACKFILL_CHUNK_ROWS", chunk)
    finish = MediaIndexStore._finish_backfills
    monkeypatch.setattr(MediaIndexStore, "_finish_backfills", lambda self: None)
    first, second = MediaIndexStore(legacy_db), MediaIndexStore(legacy_db)
    try:
        assert first._fill_model_id_chunk()  # decides the spaces
        # Spaces drain in sorted order: "m2:..." first, whose one row the first chunk fills.
        for store in (second, first, second):
            assert store._fill_model_id_chunk()
        filled = 2 * chunk
        assert _models(legacy_db) == {"m:1": filled, "m2": 1, None: ROWS - filled}
    finally:
        first.close()
        second.close()
    assert _rewrites(legacy_db) == filled + 1  # m2's row

    monkeypatch.setattr(MediaIndexStore, "_finish_backfills", finish)
    MediaIndexStore(legacy_db).close()
    assert _rewrites(legacy_db) == ROWS + 1  # each row once, none twice
    assert _models(legacy_db) == {"m:1": ROWS, "m2": 1}
    assert _pending_backfill(legacy_db) is None


def test_a_late_decision_leaves_another_openers_fill_alone(
    legacy_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An opener whose decision comes after another's records nothing, so the spaces the
    other has already filled are not queued again."""
    monkeypatch.setattr(MediaIndexStore, "_finish_backfills", lambda self: None)
    first, second = MediaIndexStore(legacy_db), MediaIndexStore(legacy_db)
    write_transaction = MediaIndexStore._write_transaction
    interleaved = False

    def first_decides_and_fills_meanwhile(
        self: MediaIndexStore,
    ) -> contextlib.AbstractContextManager[float]:
        nonlocal interleaved
        if self is second and not interleaved:
            interleaved = True
            assert first._fill_model_id_chunk()  # decides
            assert first._fill_model_id_chunk()  # fills "m2:..." and drops it
        return write_transaction(self)

    monkeypatch.setattr(MediaIndexStore, "_write_transaction", first_decides_and_fills_meanwhile)
    try:
        assert second._fill_model_id_chunk()
        assert interleaved
        assert _pending_backfill(legacy_db) == json.dumps({SPACE: "m:1"})
        while second._fill_model_id_chunk():
            pass
    finally:
        first.close()
        second.close()
    assert _rewrites(legacy_db) == ROWS + 1
    assert _models(legacy_db) == {"m:1": ROWS, "m2": 1}


def test_a_fill_queued_by_an_earlier_build_resumes(tmp_path: Path) -> None:
    """An index whose spaces an earlier build decided in init, filling one row of each and
    queueing the rest, finishes the fill without deciding again."""
    db = tmp_path / "queued.db"
    _build_index(db)
    with contextlib.closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(
            "UPDATE file_vectors SET model_id = NULL WHERE layout_space_id = ? AND path > ?",
            (SPACE, str(tmp_path / "img000.png")),
        )
        conn.execute(
            "INSERT INTO store_meta(key, value) VALUES ('file_vectors_model_id_backfill', ?)",
            (json.dumps({SPACE: "m:1", OTHER_SPACE: "m2"}, sort_keys=True),),
        )
    _log_rewrites(db)
    MediaIndexStore(db).close()
    assert _rewrites(db) == ROWS - 1
    assert _models(db) == {"m:1": ROWS, "m2": 1}
    assert _pending_backfill(db) is None


def test_model_id_index_is_built_after_init_and_before_any_fill(
    legacy_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Building the (space, model) index reads every file vector, so init leaves it to the
    transaction that decides the spaces; every fill chunk finds it built."""
    with monkeypatch.context() as patch:
        patch.setattr(MediaIndexStore, "_finish_backfills", lambda self: None)
        MediaIndexStore(legacy_db).close()
        MediaIndexStore(legacy_db).close()  # reopened before deciding, too
    assert "idx_vectors_space_model" not in _index_names(legacy_db)

    fill_chunk: Callable[[MediaIndexStore], bool] = MediaIndexStore._fill_model_id_chunk
    indexed_before: list[bool] = []

    def check_and_fill(self: MediaIndexStore) -> bool:
        indexed_before.append("idx_vectors_space_model" in _index_names(legacy_db))
        return fill_chunk(self)

    monkeypatch.setattr(MediaIndexStore, "_fill_model_id_chunk", check_and_fill)
    MediaIndexStore(legacy_db).close()
    assert indexed_before[0] is False  # the decision builds it
    assert all(indexed_before[1:])
    assert _models(legacy_db) == {"m:1": ROWS, "m2": 1}


def test_an_upgraded_index_opens_without_a_second_write_transaction(
    legacy_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once the backfills are done, opening takes the write lock for init alone and writes
    nothing, so it pays no fsync of a fresh WAL's header; creating an index has nothing to
    backfill either."""
    MediaIndexStore(legacy_db).close()

    def no_write_transaction(self: MediaIndexStore) -> None:
        raise AssertionError("opened a write transaction with no backfill pending")

    init = MediaIndexStore._init_schema
    wal = Path(f"{legacy_db}-wal")
    wal_after_init: list[int] = []

    def init_and_measure(self: MediaIndexStore) -> None:
        init(self)
        wal_after_init.append(wal.stat().st_size if wal.exists() else 0)

    monkeypatch.setattr(MediaIndexStore, "_write_transaction", no_write_transaction)
    monkeypatch.setattr(MediaIndexStore, "_init_schema", init_and_measure)
    assert not wal.exists()  # the last close checkpointed and removed it
    MediaIndexStore(legacy_db).close()
    assert wal_after_init == [0]
    MediaIndexStore(legacy_db.parent / "new.db").close()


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


# Indexes from before file_vectors.unit_count, or before video file vectors were pooled from
# their visual segments alone (#76). Counting scans unit_vectors, re-pooling reads the visual
# unit vectors, and both rewrite file_vectors rows, so init must do neither.

VIDEOS = 10


def _unit_count(i: int) -> int:
    return i % 3 + 1


def _axis(axis: int) -> np.ndarray:
    vec = np.zeros(DIM, dtype=np.float32)
    vec[axis] = 1.0
    return vec


def _build_unit_index(db: Path) -> None:
    """``ROWS`` images with one to three units and ``VIDEOS`` videos whose file vectors still
    pool their ``#vaudio=`` units, all in ``SPACE``."""
    store = MediaIndexStore(db)
    try:
        for i in range(ROWS):
            path = str(db.parent / f"img{i:03d}.png")
            store.upsert_indexed_file(
                path=path,
                root_path=str(db.parent),
                size=1,
                mtime_ns=1,
                digest=f"sha-{i}",
                kind="image",
                width=4,
                height=4,
                layout_space_id=SPACE,
                vector=np.full(DIM, i + 1, dtype=np.float32),
                units=[
                    UnitRecord(unit_id=f"{path}#{u}", kind="image", unit_index=u)
                    for u in range(_unit_count(i))
                ],
                model_id="m:1",
            )
        for i in range(VIDEOS):
            path = str(db.parent / f"clip{i:03d}.mp4")
            store.upsert_indexed_file(
                path=path,
                root_path=str(db.parent),
                size=1,
                mtime_ns=1,
                digest=f"sha-clip-{i}",
                kind="video",
                width=4,
                height=4,
                layout_space_id=SPACE,
                vector=(_axis(0) + _axis(1)) / np.sqrt(2.0),
                units=[
                    UnitRecord(
                        unit_id=f"{path}#vseg={u}", kind="video", unit_index=u, vector=_axis(0)
                    )
                    for u in range(2)
                ]
                + [
                    UnitRecord(
                        unit_id=f"{path}#vaudio=0", kind="video", unit_index=2, vector=_axis(1)
                    )
                ],
                model_id="m:1",
            )
    finally:
        store.close()


def _expected_unit_counts() -> dict[str, int]:
    counts = {f"img{i:03d}.png": _unit_count(i) for i in range(ROWS)}
    return counts | {f"clip{i:03d}.mp4": 3 for i in range(VIDEOS)}


def _unit_counts(db: Path) -> dict[str, int]:
    with contextlib.closing(sqlite3.connect(db)) as conn:
        return {
            Path(path).name: int(n)
            for path, n in conn.execute("SELECT path, unit_count FROM file_vectors")
        }


def _audio_weights(db: Path) -> dict[str, float]:
    """Each video's file vector component on the ``#vaudio=`` axis: 0 once re-pooled."""
    with contextlib.closing(sqlite3.connect(db)) as conn:
        rows = conn.execute(
            "SELECT v.path, v.vector_blob FROM file_vectors AS v "
            "JOIN files AS f ON f.path = v.path WHERE f.kind = 'video'"
        )
        return {
            Path(path).name: float(np.frombuffer(blob, dtype=np.float32)[1]) for path, blob in rows
        }


def _meta(db: Path) -> dict[str, str]:
    with contextlib.closing(sqlite3.connect(db)) as conn:
        return {str(k): str(v) for k, v in conn.execute("SELECT key, value FROM store_meta")}


@pytest.fixture
def pre_unit_count_db(tmp_path: Path) -> Path:
    db = tmp_path / "pre-unit-count.db"
    _build_unit_index(db)
    with contextlib.closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("ALTER TABLE file_vectors DROP COLUMN unit_count")
    _log_rewrites(db)
    return db


@pytest.fixture
def pre_repool_db(tmp_path: Path) -> Path:
    db = tmp_path / "pre-repool.db"
    _build_unit_index(db)
    with contextlib.closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("DELETE FROM store_meta WHERE key = 'video_visual_file_vectors_v1'")
    _log_rewrites(db)
    return db


def _record_init_reads(monkeypatch: pytest.MonkeyPatch) -> dict[str, set[str]]:
    """Collect the tables init reads, and stop the store before its post-init backfills."""
    monkeypatch.setattr(MediaIndexStore, "_finish_backfills", lambda self: None)
    return _record_locked_reads(monkeypatch)


def test_unit_count_upgrade_reads_no_units_and_rewrites_no_rows_inside_init(
    pre_unit_count_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Init only adds the column; the counts are filled after it commits."""
    with monkeypatch.context() as patch:
        init_reads = _record_init_reads(patch)
        MediaIndexStore(pre_unit_count_db).close()
    assert "unit_vectors" not in init_reads
    assert _rewrites(pre_unit_count_db) == 0

    MediaIndexStore(pre_unit_count_db).close()
    assert _unit_counts(pre_unit_count_db) == _expected_unit_counts()
    assert _rewrites(pre_unit_count_db) == sum(n > 1 for n in _expected_unit_counts().values())


def test_video_repool_upgrade_reads_no_units_and_rewrites_no_rows_inside_init(
    pre_repool_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Init only records the re-pool; it runs after init commits and is marked done last."""
    generation = int(_meta(pre_repool_db).get("vector_generation", "0"))
    with monkeypatch.context() as patch:
        init_reads = _record_init_reads(patch)
        MediaIndexStore(pre_repool_db).close()
    assert "unit_vectors" not in init_reads
    assert _rewrites(pre_repool_db) == 0
    assert min(_audio_weights(pre_repool_db).values()) > 0.5
    assert "video_visual_file_vectors_v1" not in _meta(pre_repool_db)

    MediaIndexStore(pre_repool_db).close()
    assert _audio_weights(pre_repool_db) == {f"clip{i:03d}.mp4": 0.0 for i in range(VIDEOS)}
    assert _rewrites(pre_repool_db) == VIDEOS
    meta = _meta(pre_repool_db)
    assert meta["video_visual_file_vectors_v1"] == "1"
    assert int(meta["vector_generation"]) > generation


@pytest.mark.parametrize(
    ("db_fixture", "chunk_method", "chunk_rows", "rewritten", "audio_weight"),
    [
        (
            "pre_unit_count_db",
            "_fill_unit_count_chunk",
            "_UNIT_COUNT_BACKFILL_CHUNK_ROWS",
            sum(n > 1 for n in _expected_unit_counts().values()),
            # Built by current code, so the re-pool is already marked done and must not run.
            np.float32(1 / np.sqrt(2.0)),
        ),
        ("pre_repool_db", "_repool_video_chunk", "_VIDEO_REPOOL_CHUNK_ROWS", VIDEOS, 0.0),
    ],
)
def test_unit_backfills_commit_in_bounded_chunks(
    db_fixture: str,
    chunk_method: str,
    chunk_rows: str,
    rewritten: int,
    audio_weight: float,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each write transaction rewrites a bounded chunk, and another writer gets the lock
    between chunks; resuming from a store closed part way rewrites no row twice."""
    db: Path = request.getfixturevalue(db_fixture)
    chunk = 4
    monkeypatch.setattr(store_module, chunk_rows, chunk)
    fill_chunk: Callable[[MediaIndexStore], bool] = getattr(MediaIndexStore, chunk_method)
    per_chunk: list[int] = []

    def fill_and_check(self: MediaIndexStore) -> bool:
        before = _rewrites(db)
        more = fill_chunk(self)
        per_chunk.append(_rewrites(db) - before)
        with contextlib.closing(sqlite3.connect(db, timeout=0)) as other:
            other.execute("BEGIN IMMEDIATE")
            other.execute("COMMIT")
        return more

    monkeypatch.setattr(MediaIndexStore, chunk_method, fill_and_check)
    with monkeypatch.context() as patch:
        # Two stores open before either drains; each fills one chunk, then both close.
        patch.setattr(MediaIndexStore, "_finish_backfills", lambda self: None)
        first, second = MediaIndexStore(db), MediaIndexStore(db)
        try:
            assert getattr(first, chunk_method)()
            assert getattr(second, chunk_method)()
        finally:
            first.close()
            second.close()
    MediaIndexStore(db).close()

    assert len(per_chunk) >= 3
    assert max(per_chunk) <= chunk
    assert sum(per_chunk) == rewritten == _rewrites(db)
    assert _unit_counts(db) == _expected_unit_counts()
    assert _audio_weights(db) == {f"clip{i:03d}.mp4": audio_weight for i in range(VIDEOS)}
    meta = _meta(db)
    assert meta["video_visual_file_vectors_v1"] == "1"
    assert not {"file_vectors_unit_count_backfill", "video_visual_file_vectors_repool"} & set(meta)


# Indexes from before images awaited a transparency check (#82). Marking reads every
# file vector's key and each one's ``files`` row, so init must leave it to the backfills.

ALPHA_MARK_KEY = "file_vectors_alpha_unchecked_mark"
IMAGES = {f"img{i:03d}.png" for i in range(ROWS)}


@pytest.fixture
def pre_alpha_mixed_db(tmp_path: Path) -> Path:
    """``ROWS`` images and ``VIDEOS`` videos, from before the marks."""
    db = tmp_path / "pre-alpha-mixed.db"
    _build_unit_index(db)
    _drop_alpha_marks(db)
    return db


def test_alpha_upgrade_reads_no_vector_keys_inside_init(
    pre_alpha_mixed_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Init only creates the side table and records the marking; it runs after init commits."""
    with monkeypatch.context() as patch:
        init_reads = _record_init_reads(patch)
        MediaIndexStore(pre_alpha_mixed_db).close()
    # Init may ask whether file_vectors has a row, but reads none of its keys.
    assert init_reads["file_vectors"] <= {""}, f"init read {init_reads['file_vectors']}"
    assert "kind" not in init_reads["files"]
    assert _alpha_marks(pre_alpha_mixed_db) == set()
    assert _meta(pre_alpha_mixed_db)[ALPHA_MARK_KEY] == "null"

    MediaIndexStore(pre_alpha_mixed_db).close()
    assert _alpha_marks(pre_alpha_mixed_db) == IMAGES
    assert ALPHA_MARK_KEY not in _meta(pre_alpha_mixed_db)


def test_alpha_marking_commits_in_bounded_chunks(
    pre_alpha_mixed_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each write transaction marks the images among a bounded chunk of keys and another
    writer gets the lock between chunks; stores opened together, or reopened part way, skip
    no image."""
    db = pre_alpha_mixed_db
    chunk = 6
    monkeypatch.setattr(store_module, "_ALPHA_MARK_CHUNK_ROWS", chunk)
    mark_chunk: Callable[[MediaIndexStore], bool] = MediaIndexStore._mark_alpha_unchecked_chunk
    per_chunk: list[int] = []

    def mark_and_check(self: MediaIndexStore) -> bool:
        before = len(_alpha_marks(db))
        more = mark_chunk(self)
        per_chunk.append(len(_alpha_marks(db)) - before)
        with contextlib.closing(sqlite3.connect(db, timeout=0)) as other:
            other.execute("BEGIN IMMEDIATE")
            other.execute("COMMIT")
        return more

    monkeypatch.setattr(MediaIndexStore, "_mark_alpha_unchecked_chunk", mark_and_check)
    with monkeypatch.context() as patch:
        patch.setattr(MediaIndexStore, "_finish_backfills", lambda self: None)
        first, second = MediaIndexStore(db), MediaIndexStore(db)
        try:
            assert first._mark_alpha_unchecked_chunk()
            assert second._mark_alpha_unchecked_chunk()
        finally:
            first.close()
            second.close()
    # The ten videos' keys, "clip...", sort first: the second chunk reaches two images.
    assert _alpha_marks(db) == {"img000.png", "img001.png"}
    MediaIndexStore(db).close()

    assert len(per_chunk) == (ROWS + VIDEOS) // chunk + 1
    assert max(per_chunk) <= chunk
    assert sum(per_chunk) == ROWS
    assert _alpha_marks(db) == IMAGES
    assert ALPHA_MARK_KEY not in _meta(db)


def test_a_partly_marked_index_resumes_around_an_older_builds_writes(
    pre_alpha_mixed_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A build from before #82 sees the side table and leaves the marking pending. Images it
    indexes ahead of the cursor are marked when a new build resumes; images behind it are
    not, as images indexed after a one-shot marking were not."""
    db = pre_alpha_mixed_db
    monkeypatch.setattr(store_module, "_ALPHA_MARK_CHUNK_ROWS", ROWS // 2)
    behind, ahead = "a-behind.png", "zz-ahead.png"
    with monkeypatch.context() as patch:
        patch.setattr(MediaIndexStore, "_finish_backfills", lambda self: None)
        store = MediaIndexStore(db)
        try:
            assert store._mark_alpha_unchecked_chunk()
            cursor = json.loads(_meta(db)[ALPHA_MARK_KEY])
            assert str(db.parent / behind) < cursor[0] < str(db.parent / ahead)
            assert set() < _alpha_marks(db) < IMAGES
            # Indexing a new image writes no mark, as an older build's indexing does.
            for name in (behind, ahead):
                store.upsert_indexed_file(
                    path=str(db.parent / name),
                    root_path=str(db.parent),
                    size=1,
                    mtime_ns=1,
                    digest=f"sha-{name}",
                    kind="image",
                    width=4,
                    height=4,
                    layout_space_id=SPACE,
                    vector=np.ones(DIM, dtype=np.float32),
                    model_id="m:1",
                )
        finally:
            store.close()

    MediaIndexStore(db).close()
    assert _alpha_marks(db) == IMAGES | {ahead}
    assert ALPHA_MARK_KEY not in _meta(db)


# The protocol v2 variant cache holds a video re-pool of its own (#80). It has no size bound:
# it keeps every variant clients sent to ``embed_paths``. Each variant reads its unit blobs and
# rewrites its own ~8 KB row, so it is re-pooled in chunks too, after the file vectors.

VARIANTS = 10
IMAGE_VARIANTS = 6
EPHEMERAL_VIDEO_SPACE = f"{SPACE}|mod=video|ext=v1"
EPHEMERAL_IMAGE_SPACE = f"{SPACE}|mod=image|ext=v1"
EVICT_KEY = "video_visual_ephemeral_vectors_evict"


def _add_variants(db: Path) -> None:
    """Cache ``VARIANTS`` video variants whose vectors pool their ``#vaudio=`` unit, with
    ``IMAGE_VARIANTS`` image variants written between the first ones, and an ephemeral video."""
    store = MediaIndexStore(db)
    try:
        for i in range(VARIANTS):
            if i < IMAGE_VARIANTS:
                _add_image_variant(store, db, i)
            path = str(db.parent / f"clip{i:03d}.mp4")
            store.upsert_v2_variant(
                sha256=f"sha-{i:03d}-video",
                layout_space_id=SPACE,
                extraction_key="video:v1",
                vector=(_axis(0) + _axis(1)) / np.sqrt(2.0),
                units=[
                    UnitRecord(
                        unit_id=f"{path}#vseg={u}", kind="video", unit_index=u, vector=_axis(0)
                    )
                    for u in range(2)
                ]
                + [
                    UnitRecord(
                        unit_id=f"{path}#vaudio=0", kind="video", unit_index=2, vector=_axis(1)
                    )
                ],
                source_path=path,
                model_id="m:1",
            )
        store.put_ephemeral_vector(
            digest="sha-ephemeral", layout_space_id=EPHEMERAL_VIDEO_SPACE, vector=_axis(0)
        )
    finally:
        store.close()


def _add_image_variant(store: MediaIndexStore, db: Path, i: int) -> None:
    path = str(db.parent / f"img{i:03d}.png")
    store.upsert_v2_variant(
        sha256=f"sha-{i:03d}-image",
        layout_space_id=SPACE,
        extraction_key="image:v1",
        vector=_axis(2),
        units=[UnitRecord(unit_id=f"{path}#0", kind="image", unit_index=0)],
        source_path=path,
        model_id="m:1",
    )


def _variant_rewrites(db: Path) -> int:
    with contextlib.closing(sqlite3.connect(db)) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM variant_rewrite_log").fetchone()[0])


def _variant_shas(db: Path) -> list[str]:
    """The cached variants' shas in rowid order."""
    with contextlib.closing(sqlite3.connect(db)) as conn:
        rows = conn.execute("SELECT file_sha256 FROM v2_variant_vectors ORDER BY rowid")
        return [str(sha) for (sha,) in rows]


def _variant_axes(db: Path, axis: int) -> dict[str, float]:
    """Each cached variant's vector component on ``axis``, by sha."""
    with contextlib.closing(sqlite3.connect(db)) as conn:
        rows = conn.execute("SELECT file_sha256, vector_blob FROM v2_variant_vectors")
        return {str(sha): float(np.frombuffer(blob, dtype=np.float32)[axis]) for sha, blob in rows}


def _ephemeral_video_rows(db: Path) -> int:
    with contextlib.closing(sqlite3.connect(db)) as conn:
        return int(
            conn.execute(
                "SELECT COUNT(*) FROM ephemeral_vectors WHERE layout_space_id = ?",
                (EPHEMERAL_VIDEO_SPACE,),
            ).fetchone()[0]
        )


def _assert_variants_repooled(db: Path) -> None:
    """Video variants pool their visual units alone; image variants are left as they were."""
    audio = _variant_axes(db, 1)
    assert {sha: w for sha, w in audio.items() if sha.endswith("-video")} == {
        f"sha-{i:03d}-video": 0.0 for i in range(VARIANTS)
    }
    assert {sha: w for sha, w in _variant_axes(db, 2).items() if sha.endswith("-image")} == {
        f"sha-{i:03d}-image": 1.0 for i in range(IMAGE_VARIANTS)
    }
    meta = _meta(db)
    assert meta["video_visual_file_vectors_v1"] == "1"
    assert {k for k in meta if k.startswith("video_visual_")} == {"video_visual_file_vectors_v1"}
    assert _ephemeral_video_rows(db) == 0


@pytest.fixture
def pre_variant_repool_db(tmp_path: Path) -> Path:
    db = tmp_path / "pre-variant-repool.db"
    _build_unit_index(db)
    _add_variants(db)
    with contextlib.closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("DELETE FROM store_meta WHERE key = 'video_visual_file_vectors_v1'")
        conn.execute("CREATE TABLE variant_rewrite_log (sha TEXT NOT NULL)")
        conn.execute(
            "CREATE TRIGGER log_variant_rewrites AFTER UPDATE ON v2_variant_vectors "
            "BEGIN INSERT INTO variant_rewrite_log VALUES (new.file_sha256); END"
        )
    _log_rewrites(db)
    return db


@dataclass(frozen=True)
class _Transaction:
    """What one backfill write transaction committed, read once it had."""

    file_rewrites: int
    variant_rewrites: int
    meta: dict[str, str]
    ephemeral_video_rows: int
    paused_s: float  # how long the store slept between the previous commit and this transaction
    image_cache_rows: tuple[int, int]  # image ephemeral vectors and image variants left


def _record_transactions(monkeypatch: pytest.MonkeyPatch, db: Path) -> list[_Transaction]:
    """Record each write transaction a store commits after init, with the time it slept before
    it, and have another writer take the lock, without waiting, as soon as each one commits."""
    write_transaction = MediaIndexStore._write_transaction
    sleep = time.sleep
    committed: list[_Transaction] = []
    slept = [0.0]

    def recording_sleep(seconds: float) -> None:
        slept[0] += seconds
        sleep(seconds)

    @contextlib.contextmanager
    def recording(self: MediaIndexStore) -> Iterator[float]:
        paused_s, slept[0] = slept[0], 0.0
        files, variants = _rewrites(db), _variant_rewrites(db)
        with write_transaction(self) as now:
            yield now
        committed.append(
            _Transaction(
                file_rewrites=_rewrites(db) - files,
                variant_rewrites=_variant_rewrites(db) - variants,
                meta=_meta(db),
                ephemeral_video_rows=_ephemeral_video_rows(db),
                paused_s=paused_s,
                image_cache_rows=_image_cache_rows(db),
            )
        )
        with contextlib.closing(sqlite3.connect(db, timeout=0)) as other:
            other.execute("BEGIN IMMEDIATE")
            other.execute("COMMIT")

    monkeypatch.setattr(MediaIndexStore, "_write_transaction", recording)
    monkeypatch.setattr(time, "sleep", recording_sleep)
    return committed


def _variants_passed(tx: _Transaction, shas: list[str]) -> int:
    """How many cached variants, in rowid order, the re-pool had passed once ``tx`` committed."""
    if tx.meta.get("video_visual_file_vectors_v1") == "1":
        return len(shas)
    cursor = tx.meta.get("video_visual_variant_vectors_repool", "null")
    return 0 if cursor == "null" else shas.index(json.loads(cursor)[0]) + 1


@pytest.mark.parametrize(
    ("chunk", "scan", "scan_ends_a_chunk"),
    [
        (2, 3, True),  # rows alternate image, video: some three rows hold one video
        (5, 256, False),  # the last chunk ends on the last key: the next one finds no key
    ],
)
def test_variant_repool_commits_in_bounded_chunks(
    chunk: int,
    scan: int,
    scan_ends_a_chunk: bool,
    pre_variant_repool_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each transaction re-pools a bounded number of variants and walks a bounded number of
    cached variants, another writer gets the lock between them, and the re-pool is marked done,
    with the ephemeral video vectors evicted, only by the last."""
    db = pre_variant_repool_db
    monkeypatch.setattr(store_module, "_VIDEO_VARIANT_REPOOL_CHUNK_ROWS", chunk)
    monkeypatch.setattr(store_module, "_VIDEO_VARIANT_REPOOL_SCAN_ROWS", scan)
    committed = _record_transactions(monkeypatch, db)
    MediaIndexStore(db).close()

    repooling = [tx for tx in committed if tx.variant_rewrites]
    assert sum(tx.variant_rewrites for tx in committed) == VARIANTS == _variant_rewrites(db)
    assert max(tx.variant_rewrites for tx in committed) <= chunk
    assert len(repooling) >= VARIANTS // chunk
    assert all(tx.file_rewrites == 0 for tx in repooling)  # after the file vectors' chunks
    # Each transaction passes at most ``scan`` cached variants, image variants included.
    shas = _variant_shas(db)
    passed = [_variants_passed(tx, shas) for tx in committed]
    assert max(b - a for a, b in itertools.pairwise([0, *passed])) <= scan
    queued = next(
        i for i, tx in enumerate(committed) if "video_visual_variant_vectors_repool" in tx.meta
    )
    evicting = next(i for i, tx in enumerate(committed) if EVICT_KEY in tx.meta)
    variant_chunks = committed[queued + 1 : evicting + 1]
    assert any(tx.variant_rewrites < chunk for tx in variant_chunks[:-1]) == scan_ends_a_chunk
    assert [tx.meta.get("video_visual_file_vectors_v1") for tx in committed[-2:]] == [None, "1"]
    assert [tx.ephemeral_video_rows for tx in committed[-2:]] == [1, 0]
    _assert_variants_repooled(db)


_KILL_IN_SECOND_VARIANT_CHUNK = """
import os, signal, sys
from pathlib import Path
from media_index import store
from media_index.store import MediaIndexStore

store._VIDEO_VARIANT_REPOOL_CHUNK_ROWS = 2
init = MediaIndexStore._init_schema
rewrites = 0

def die_in_second_chunk() -> None:
    global rewrites
    rewrites += 1
    if rewrites == 3:  # the first re-pool of the second chunk, before it commits
        os.kill(os.getpid(), signal.SIGKILL)

def init_then_arm(self: MediaIndexStore) -> None:
    init(self)
    self._conn.create_function("die_in_second_chunk", 0, die_in_second_chunk)
    self._conn.execute(
        "CREATE TEMP TRIGGER die AFTER UPDATE ON main.v2_variant_vectors "
        "BEGIN SELECT die_in_second_chunk(); END"
    )

MediaIndexStore._init_schema = init_then_arm
MediaIndexStore(Path(sys.argv[1]))
"""


def test_variant_repool_resumes_after_a_kill(pre_variant_repool_db: Path) -> None:
    """A process killed inside a variant chunk loses only that chunk; the next open resumes
    after the last committed one and re-pools each variant once."""
    db = pre_variant_repool_db
    killed = subprocess.run(
        [sys.executable, "-c", _KILL_IN_SECOND_VARIANT_CHUNK, str(db)], check=False
    )
    assert killed.returncode == -signal.SIGKILL
    assert _variant_rewrites(db) == 2  # the first chunk committed
    assert _rewrites(db) == VIDEOS
    meta = _meta(db)
    assert "video_visual_file_vectors_v1" not in meta
    assert json.loads(meta["video_visual_variant_vectors_repool"]) == [
        "sha-001-video",
        SPACE,
        "video:v1",
    ]
    assert _ephemeral_video_rows(db) == 1
    file_rows = _file_vector_stamps(db)

    MediaIndexStore(db).close()
    assert _variant_rewrites(db) == VARIANTS
    assert _rewrites(db) == VIDEOS  # the file vectors are not re-pooled again
    assert _file_vector_stamps(db) == file_rows
    _assert_variants_repooled(db)


def _file_vector_stamps(db: Path) -> dict[str, float]:
    with contextlib.closing(sqlite3.connect(db)) as conn:
        return {
            str(p): float(t) for p, t in conn.execute("SELECT path, updated_at FROM file_vectors")
        }


def test_variant_repool_is_shared_by_stores_opened_together(
    pre_variant_repool_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two stores taking turns re-pool each variant once and stop together."""
    db = pre_variant_repool_db
    monkeypatch.setattr(store_module, "_VIDEO_VARIANT_REPOOL_CHUNK_ROWS", 3)
    monkeypatch.setattr(MediaIndexStore, "_finish_backfills", lambda self: None)
    first, second = MediaIndexStore(db), MediaIndexStore(db)
    try:
        turns = 0
        for store in itertools.cycle((first, second)):
            if not store._repool_video_chunk():
                break
            turns += 1
        assert not second._repool_video_chunk()
    finally:
        first.close()
        second.close()
    assert turns >= 1 + VARIANTS // 3  # the file vectors, then the variants in chunks
    assert _rewrites(db) == VIDEOS
    assert _variant_rewrites(db) == VARIANTS
    _assert_variants_repooled(db)


@pytest.mark.parametrize(
    ("change", "rewrites"),
    [
        # As VACUUM may: in order, but none where it was.
        ("UPDATE v2_variant_vectors SET rowid = rowid + 100", VARIANTS),
        # The walk starts over and re-pools the first chunk's two variants again.
        ("DELETE FROM v2_variant_vectors WHERE file_sha256 = 'sha-001-video'", VARIANTS + 1),
    ],
)
def test_variant_repool_keeps_its_place_by_key(
    change: str, rewrites: int, pre_variant_repool_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cursor finds its last row's rowid again by key, so renumbered rows keep the
    place; once that row is gone, the walk starts over and still re-pools every variant."""
    db = pre_variant_repool_db
    monkeypatch.setattr(store_module, "_VIDEO_VARIANT_REPOOL_CHUNK_ROWS", 2)
    with monkeypatch.context() as patch:
        patch.setattr(MediaIndexStore, "_finish_backfills", lambda self: None)
        store = MediaIndexStore(db)
        try:
            assert store._repool_video_chunk()  # the file vectors
            assert store._repool_video_chunk()  # i0, v0, i1, v1
        finally:
            store.close()
    assert json.loads(_meta(db)["video_visual_variant_vectors_repool"])[0] == "sha-001-video"
    with contextlib.closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(change)
    before = _variant_rewrites(db) - 2  # the first chunk's, not the change's own
    MediaIndexStore(db).close()
    assert _variant_rewrites(db) - before == rewrites
    audio = _variant_axes(db, 1)
    assert all(w == 0.0 for sha, w in audio.items() if sha.endswith("-video"))
    assert _meta(db)["video_visual_file_vectors_v1"] == "1"


@pytest.mark.parametrize(
    ("cursor", "value"),
    [
        ("video_visual_file_vectors_repool", json.dumps(["clip003.mp4", SPACE])),
        ("video_visual_variant_vectors_repool", json.dumps(["sha-001-video", SPACE, "video:v1"])),
        (EVICT_KEY, json.dumps(["sha-ephemeral", EPHEMERAL_VIDEO_SPACE])),
    ],
)
def test_a_repool_an_older_build_finished_drops_a_newer_builds_cursor(
    cursor: str, value: str, pre_variant_repool_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Older builds re-pool what is left in one go and mark the re-pool done, leaving a newer
    build's cursor behind: the next open drops it and re-pools nothing again."""
    db = pre_variant_repool_db
    with contextlib.closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("INSERT INTO store_meta VALUES ('video_visual_file_vectors_v1', '1')")
        conn.execute("INSERT INTO store_meta VALUES (?, ?)", (cursor, value))
    committed = _record_transactions(monkeypatch, db)
    MediaIndexStore(db).close()
    assert cursor not in _meta(db)
    assert committed == []
    assert _rewrites(db) == _variant_rewrites(db) == 0
    assert _ephemeral_video_rows(db) == 1


# The re-pool's other two steps read in proportion to tables with no bound of their own (#88):
# the file vectors' walk once few videos are left, and the eviction of ephemeral video vectors.


def _file_vector_keys(db: Path) -> list[tuple[str, str]]:
    with contextlib.closing(sqlite3.connect(db)) as conn:
        rows = conn.execute(
            "SELECT path, layout_space_id FROM file_vectors ORDER BY path, layout_space_id"
        )
        return [(str(path), str(space)) for path, space in rows]


def _files_passed(tx: _Transaction, keys: list[tuple[str, str]]) -> int:
    """How many file vectors, in key order, the re-pool had passed once ``tx`` committed."""
    cursor = tx.meta.get("video_visual_file_vectors_repool")
    if cursor is None:
        return len(keys)
    return 0 if cursor == "null" else keys.index(tuple(json.loads(cursor))) + 1


def test_file_repool_walks_a_bounded_number_of_keys(
    pre_variant_repool_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The videos' keys sort before the images': past the last video, each transaction still
    walks at most the scan bound of file vector keys, not every key left."""
    db = pre_variant_repool_db
    monkeypatch.setattr(store_module, "_VIDEO_REPOOL_CHUNK_ROWS", 4)
    monkeypatch.setattr(store_module, "_VIDEO_REPOOL_SCAN_ROWS", 8, raising=False)
    committed = _record_transactions(monkeypatch, db)
    MediaIndexStore(db).close()

    keys = _file_vector_keys(db)
    assert len(keys) - VIDEOS > 8  # more keys follow the last video than one walk takes
    passed = [_files_passed(tx, keys) for tx in committed]
    assert max(b - a for a, b in itertools.pairwise([0, *passed])) <= 8
    assert max(tx.file_rewrites for tx in committed) <= 4
    assert sum(tx.file_rewrites for tx in committed) == VIDEOS == _rewrites(db)
    assert _audio_weights(db) == {f"clip{i:03d}.mp4": 0.0 for i in range(VIDEOS)}
    _assert_variants_repooled(db)


SKIPPED_VIDEOS = "('clip000.mp4', 'clip001.mp4', 'clip002.mp4', 'clip003.mp4', 'clip009.mp4')"


@pytest.mark.parametrize(
    "change",
    [
        f"UPDATE file_vectors SET decode_fallback = 1 WHERE substr(path, -11) IN {SKIPPED_VIDEOS}",
        "UPDATE unit_vectors SET vector_blob = NULL "
        f"WHERE unit_id LIKE '%#vseg=%' AND substr(path, -11) IN {SKIPPED_VIDEOS}",
    ],
)
def test_file_repool_skips_videos_it_cannot_repool(
    change: str, pre_variant_repool_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Videos decoded by a fallback, or with no visual unit vectors, keep their vectors and do
    not count toward a chunk's re-pools."""
    db = pre_variant_repool_db
    with contextlib.closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(change)
    monkeypatch.setattr(store_module, "_VIDEO_REPOOL_CHUNK_ROWS", 4)
    committed = _record_transactions(monkeypatch, db)
    MediaIndexStore(db).close()

    # The first chunk walks past the skipped videos to re-pool clip004-007.
    assert json.loads(committed[0].meta["video_visual_file_vectors_repool"])[0].endswith(
        "clip007.mp4"
    )
    skipped = {f"clip{i:03d}.mp4" for i in (0, 1, 2, 3, 9)}
    assert [tx.file_rewrites for tx in committed[:2]] == [4, 1]
    assert {name for name, w in _audio_weights(db).items() if w != 0.0} == skipped


EPHEMERAL_PAIRS = 7  # image then video ephemerals after ``_add_variants``' video one


def _ephemeral_image_rows(db: Path) -> int:
    with contextlib.closing(sqlite3.connect(db)) as conn:
        return int(
            conn.execute(
                "SELECT COUNT(*) FROM ephemeral_vectors WHERE layout_space_id = ?",
                (EPHEMERAL_IMAGE_SPACE,),
            ).fetchone()[0]
        )


@pytest.fixture
def ephemeral_db(pre_variant_repool_db: Path) -> Path:
    """``pre_variant_repool_db`` with image and video ephemeral vectors cached in turn."""
    db = pre_variant_repool_db
    with contextlib.closing(sqlite3.connect(db)) as conn, conn:
        for i in range(EPHEMERAL_PAIRS):
            for space in (EPHEMERAL_IMAGE_SPACE, EPHEMERAL_VIDEO_SPACE):
                conn.execute(
                    "INSERT INTO ephemeral_vectors "
                    "(file_sha256, layout_space_id, dim, vector_blob, created_at) "
                    "VALUES (?, ?, ?, ?, 1.0)",
                    (f"sha-ephemeral-{i}", space, DIM, _axis(0).tobytes()),
                )
    return db


def test_ephemeral_video_eviction_commits_in_bounded_chunks(
    ephemeral_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each transaction walks a bounded number of ephemeral vectors and evicts the video ones
    among them; the re-pool is marked done only by the last, and image ones stay."""
    db = ephemeral_db
    monkeypatch.setattr(store_module, "_VIDEO_EPHEMERAL_EVICT_ROWS", 3, raising=False)
    committed = _record_transactions(monkeypatch, db)
    MediaIndexStore(db).close()

    videos = 1 + EPHEMERAL_PAIRS
    counts = [videos, *(tx.ephemeral_video_rows for tx in committed)]
    evicted = [a - b for a, b in itertools.pairwise(counts)]
    assert sum(evicted) == videos
    assert max(evicted) <= 2  # three rows in turn hold at most two video ones
    evicting = [tx for tx, n in zip(committed, evicted, strict=True) if n]
    assert all(EVICT_KEY in tx.meta for tx in evicting[:-1])
    assert [tx.meta.get("video_visual_file_vectors_v1") for tx in committed[-2:]] == [None, "1"]
    assert all(tx.file_rewrites == tx.variant_rewrites == 0 for tx in evicting)
    assert _ephemeral_image_rows(db) == EPHEMERAL_PAIRS
    _assert_variants_repooled(db)


@pytest.mark.parametrize(
    ("change", "images_left"),
    [
        # As VACUUM may: rowid 2, the kept row's old place, now holds a video row.
        ("UPDATE ephemeral_vectors SET rowid = rowid - 3", EPHEMERAL_PAIRS),
        # The walk starts over: the image row it kept last is gone.
        (
            "DELETE FROM ephemeral_vectors WHERE file_sha256 = 'sha-ephemeral-0' "
            f"AND layout_space_id = '{EPHEMERAL_IMAGE_SPACE}'",
            EPHEMERAL_PAIRS - 1,
        ),
    ],
)
def test_ephemeral_video_eviction_keeps_its_place_by_key(
    change: str, images_left: int, ephemeral_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The eviction finds the last row it kept again by key, so renumbered rows keep the place;
    once that row is gone, the walk starts over and still evicts every video vector."""
    db = ephemeral_db
    monkeypatch.setattr(store_module, "_VIDEO_EPHEMERAL_EVICT_ROWS", 3, raising=False)
    with monkeypatch.context() as patch:
        patch.setattr(MediaIndexStore, "_finish_backfills", lambda self: None)
        store = MediaIndexStore(db)
        try:
            while EVICT_KEY not in _meta(db):
                assert store._repool_video_chunk()
            # The variant cache's cursor stays on its last row, past which an older build that
            # finds it re-pools nothing again.
            variant_cursor = json.loads(_meta(db)["video_visual_variant_vectors_repool"])
            assert variant_cursor[0] == _variant_shas(db)[-1]
            assert store._repool_video_chunk()  # v, i0, v0: keeps i0
        finally:
            store.close()
    assert json.loads(_meta(db)[EVICT_KEY]) == ["sha-ephemeral-0", EPHEMERAL_IMAGE_SPACE]
    assert _ephemeral_video_rows(db) == EPHEMERAL_PAIRS - 1
    with contextlib.closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(change)
    MediaIndexStore(db).close()
    assert _ephemeral_video_rows(db) == 0
    assert _ephemeral_image_rows(db) == images_left
    _assert_variants_repooled(db)


def test_backfills_pause_before_every_transaction(
    pre_variant_repool_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A writer waiting in SQLite's busy handler gets the lock after init and between two fills
    too, not only between two chunks of one fill."""
    db = pre_variant_repool_db
    with contextlib.closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("ALTER TABLE file_vectors DROP COLUMN unit_count")
    committed = _record_transactions(monkeypatch, db)
    MediaIndexStore(db).close()

    # The unit counts take one transaction, then the video re-pool begins.
    assert committed[0].meta["video_visual_file_vectors_repool"] == "null"
    assert "file_vectors_unit_count_backfill" not in committed[0].meta
    # The first waits too: init's own transaction commits just before it.
    assert all(tx.paused_s >= store_module._BACKFILL_PAUSE_S for tx in committed)


def test_an_eviction_stops_once_an_older_build_finishes_it(
    ephemeral_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An older build opened meanwhile evicts the rest in one go and marks the re-pool done, as
    builds before #88 do: the next chunk drops the cursors and walks no further."""
    db = ephemeral_db
    monkeypatch.setattr(MediaIndexStore, "_finish_backfills", lambda self: None)
    store = MediaIndexStore(db)
    try:
        while EVICT_KEY not in _meta(db):
            assert store._repool_video_chunk()
        with contextlib.closing(sqlite3.connect(db)) as conn, conn:
            conn.execute("DELETE FROM store_meta WHERE key = 'video_visual_variant_vectors_repool'")
            conn.execute(
                "DELETE FROM ephemeral_vectors WHERE layout_space_id LIKE '%|mod=video|ext=%'"
            )
            conn.execute("INSERT INTO store_meta VALUES ('video_visual_file_vectors_v1', '1')")
            conn.execute(
                "INSERT INTO ephemeral_vectors "
                "(file_sha256, layout_space_id, dim, vector_blob, created_at) "
                "VALUES ('sha-fresh', ?, ?, ?, 1.0)",
                (EPHEMERAL_VIDEO_SPACE, DIM, _axis(0).tobytes()),
            )
        assert not store._repool_video_chunk()
    finally:
        store.close()
    assert EVICT_KEY not in _meta(db)
    assert _ephemeral_video_rows(db) == 1  # computed after the re-pool, so it stays
    assert _ephemeral_image_rows(db) == EPHEMERAL_PAIRS


# Indexes from before #82 whose content-addressed caches hold image vectors computed without
# compositing transparency (#90). Neither cache has a bound, so init leaves their eviction to the
# backfills. It creates alpha_unchecked_vectors, which older builds take to mean the caches are
# evicted, only once they are.

ALPHA_EVICT_KEYS = ("alpha_image_ephemeral_vectors_evict", "alpha_image_variant_vectors_evict")
ALPHA_TABLE = """
    CREATE TABLE alpha_unchecked_vectors (
        path TEXT NOT NULL,
        layout_space_id TEXT NOT NULL,
        PRIMARY KEY (path, layout_space_id),
        FOREIGN KEY (path, layout_space_id)
            REFERENCES file_vectors(path, layout_space_id) ON DELETE CASCADE
    ) WITHOUT ROWID
"""


def _image_cache_rows(db: Path) -> tuple[int, int]:
    """Image ephemeral vectors and image variants left."""
    with contextlib.closing(sqlite3.connect(db)) as conn:
        ephemeral = conn.execute(
            "SELECT COUNT(*) FROM ephemeral_vectors "
            "WHERE layout_space_id NOT LIKE '%|mod=%' OR layout_space_id LIKE '%|mod=image|ext=%'"
        ).fetchone()[0]
        variants = conn.execute(
            "SELECT COUNT(*) FROM v2_variant_vectors WHERE extraction_key LIKE 'image:%'"
        ).fetchone()[0]
        return int(ephemeral), int(variants)


def _variant_units(db: Path) -> dict[str, int]:
    """Cached variant units by extraction key."""
    with contextlib.closing(sqlite3.connect(db)) as conn:
        rows = conn.execute(
            "SELECT extraction_key, COUNT(*) FROM v2_variant_units GROUP BY extraction_key"
        )
        return {str(key): int(n) for key, n in rows}


@pytest.fixture
def pre_alpha_cache_db(tmp_path: Path) -> Path:
    """``pre_alpha_mixed_db``'s files with both caches full of image and video vectors, image
    ephemeral vectors two in every three rows."""
    db = tmp_path / "pre-alpha-cache.db"
    _build_unit_index(db)
    _add_variants(db)
    with contextlib.closing(sqlite3.connect(db)) as conn, conn:
        for i in range(EPHEMERAL_PAIRS):
            # SPACE names no modality, as ephemeral spaces did before they did: an image one.
            for space in (EPHEMERAL_IMAGE_SPACE, EPHEMERAL_VIDEO_SPACE, SPACE):
                conn.execute(
                    "INSERT INTO ephemeral_vectors "
                    "(file_sha256, layout_space_id, dim, vector_blob, created_at) "
                    "VALUES (?, ?, ?, ?, 1.0)",
                    (f"sha-ephemeral-{i}", space, DIM, _axis(0).tobytes()),
                )
        conn.execute("CREATE TABLE variant_rewrite_log (sha TEXT NOT NULL)")
        conn.execute(
            "CREATE TRIGGER log_variant_rewrites AFTER UPDATE ON v2_variant_vectors "
            "BEGIN INSERT INTO variant_rewrite_log VALUES (new.file_sha256); END"
        )
    _drop_alpha_marks(db)
    _log_rewrites(db)
    assert _image_cache_rows(db) == (2 * EPHEMERAL_PAIRS, IMAGE_VARIANTS)
    return db


def _assert_image_caches_evicted(db: Path) -> None:
    """Image vectors are gone from both caches with their units, video ones stay, every image
    file vector is marked, and the eviction left no key behind."""
    assert _image_cache_rows(db) == (0, 0)
    assert _ephemeral_video_rows(db) == 1 + EPHEMERAL_PAIRS
    assert _variant_units(db) == {"video:v1": 3 * VARIANTS}
    assert _alpha_marks(db) == IMAGES
    assert not {ALPHA_MARK_KEY, *ALPHA_EVICT_KEYS} & set(_meta(db))
    assert _rewrites(db) == _variant_rewrites(db) == 0


def test_image_cache_eviction_runs_after_init(
    pre_alpha_cache_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Init evicts nothing and leaves alpha_unchecked_vectors to the eviction's end, so an older
    build opened meanwhile still evicts the caches itself; the next open evicts and marks."""
    db = pre_alpha_cache_db
    with monkeypatch.context() as patch:
        patch.setattr(MediaIndexStore, "_finish_backfills", lambda self: None)
        MediaIndexStore(db).close()
    assert _image_cache_rows(db) == (2 * EPHEMERAL_PAIRS, IMAGE_VARIANTS)
    assert "alpha_unchecked_vectors" not in _index_names(db)
    meta = _meta(db)
    assert {key: meta.get(key) for key in ALPHA_EVICT_KEYS} == dict.fromkeys(
        ALPHA_EVICT_KEYS, "null"
    )
    assert ALPHA_MARK_KEY not in meta

    MediaIndexStore(db).close()
    _assert_image_caches_evicted(db)


@pytest.mark.parametrize("variant_limit", [1, 32])
def test_image_cache_eviction_commits_in_bounded_chunks(
    variant_limit: int, pre_alpha_cache_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each transaction walks a bounded number of cache rows and deletes a bounded number of
    variants, each with its units; the table and the marking come with the last one."""
    db = pre_alpha_cache_db
    monkeypatch.setattr(store_module, "_ALPHA_EVICT_SCAN_ROWS", 3, raising=False)
    monkeypatch.setattr(store_module, "_ALPHA_VARIANT_EVICT_ROWS", variant_limit, raising=False)
    committed = _record_transactions(monkeypatch, db)
    MediaIndexStore(db).close()

    counts = [(2 * EPHEMERAL_PAIRS, IMAGE_VARIANTS), *(tx.image_cache_rows for tx in committed)]
    evicted = [(a[0] - b[0], a[1] - b[1]) for a, b in itertools.pairwise(counts)]
    # Any three rows in turn of either cache hold at most two image ones, so above the limit the
    # walk's own bound holds the deletes to two.
    assert max(ephemeral for ephemeral, _ in evicted) == 2
    assert max(variants for _, variants in evicted) == min(variant_limit, 2)
    evicting = [i for i, (e, v) in enumerate(evicted) if e or v]
    marked = next(i for i, tx in enumerate(committed) if ALPHA_MARK_KEY in tx.meta)
    assert marked >= evicting[-1]  # the walk goes on past the last image variant
    assert all(set(ALPHA_EVICT_KEYS) & set(tx.meta) for tx in committed[:marked])
    assert not set(ALPHA_EVICT_KEYS) & set(committed[marked].meta)
    _assert_image_caches_evicted(db)


def test_image_cache_eviction_stops_once_an_older_build_finishes_it(
    pre_alpha_cache_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A build from before #90 opened part way finds no alpha_unchecked_vectors, so it creates
    it, queues the marking with a plain INSERT and evicts the rest in one go, as ce0be70 does.
    The next chunk drops the cursors and walks no further, and the marking still runs."""
    db = pre_alpha_cache_db
    monkeypatch.setattr(store_module, "_ALPHA_EVICT_SCAN_ROWS", 3, raising=False)
    with monkeypatch.context() as patch:
        patch.setattr(MediaIndexStore, "_finish_backfills", lambda self: None)
        store = MediaIndexStore(db)
    try:
        assert store._evict_image_caches_chunk()
        assert 0 < _image_cache_rows(db)[0] < 2 * EPHEMERAL_PAIRS
        assert "alpha_unchecked_vectors" not in _index_names(db)
        with contextlib.closing(sqlite3.connect(db)) as conn, conn:
            conn.execute(ALPHA_TABLE)
            conn.execute("INSERT INTO store_meta(key, value) VALUES (?, 'null')", (ALPHA_MARK_KEY,))
            conn.execute(
                "DELETE FROM ephemeral_vectors WHERE layout_space_id NOT LIKE '%|mod=%' "
                "OR layout_space_id LIKE '%|mod=image|ext=%'"
            )
            conn.execute("DELETE FROM v2_variant_vectors WHERE extraction_key LIKE 'image:%'")
            conn.execute(
                "INSERT INTO ephemeral_vectors "
                "(file_sha256, layout_space_id, dim, vector_blob, created_at) "
                "VALUES ('sha-fresh', ?, ?, ?, 1.0)",
                (EPHEMERAL_IMAGE_SPACE, DIM, _axis(0).tobytes()),
            )
        assert not store._evict_image_caches_chunk()
        assert not set(ALPHA_EVICT_KEYS) & set(_meta(db))
    finally:
        store.close()
    assert _image_cache_rows(db) == (1, 0)  # computed after the eviction, so it stays
    MediaIndexStore(db).close()
    assert _alpha_marks(db) == IMAGES
    assert ALPHA_MARK_KEY not in _meta(db)


_KILL_IN_SECOND_IMAGE_VARIANT_CHUNK = """
import os, signal, sys
from pathlib import Path
from media_index import store
from media_index.store import MediaIndexStore

store._ALPHA_VARIANT_EVICT_ROWS = 2
init = MediaIndexStore._init_schema
deletes = 0

def die_in_second_chunk() -> None:
    global deletes
    deletes += 1
    if deletes == 3:  # the first variant of the second chunk, before it commits
        os.kill(os.getpid(), signal.SIGKILL)

def init_then_arm(self: MediaIndexStore) -> None:
    init(self)
    self._conn.create_function("die_in_second_chunk", 0, die_in_second_chunk)
    self._conn.execute(
        "CREATE TEMP TRIGGER die AFTER DELETE ON main.v2_variant_vectors "
        "BEGIN SELECT die_in_second_chunk(); END"
    )

MediaIndexStore._init_schema = init_then_arm
MediaIndexStore(Path(sys.argv[1]))
"""


def test_image_cache_eviction_resumes_after_a_kill(pre_alpha_cache_db: Path) -> None:
    """A process killed inside a variant chunk loses only that chunk, leaving the table to
    come; the next open evicts the rest and marks every image."""
    db = pre_alpha_cache_db
    killed = subprocess.run(
        [sys.executable, "-c", _KILL_IN_SECOND_IMAGE_VARIANT_CHUNK, str(db)], check=False
    )
    assert killed.returncode == -signal.SIGKILL
    assert _image_cache_rows(db) == (0, IMAGE_VARIANTS - 2)
    assert "alpha_unchecked_vectors" not in _index_names(db)
    assert ALPHA_EVICT_KEYS[1] in _meta(db)

    MediaIndexStore(db).close()
    _assert_image_caches_evicted(db)


def test_a_decision_that_queues_no_space_ends_the_fill(
    legacy_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When no space's unit records name a model its id starts with, deciding is the fill's
    only write transaction."""
    with contextlib.closing(sqlite3.connect(legacy_db)) as conn, conn:
        conn.execute("UPDATE unit_vectors SET model_id = 'elsewhere'")
    committed = 0
    write_transaction = MediaIndexStore._write_transaction

    @contextlib.contextmanager
    def counting(self: MediaIndexStore) -> Iterator[float]:
        nonlocal committed
        with write_transaction(self) as now:
            yield now
        committed += 1

    monkeypatch.setattr(MediaIndexStore, "_write_transaction", counting)
    MediaIndexStore(legacy_db).close()
    assert committed == 1
    assert _models(legacy_db) == {None: ROWS + 1}
    assert not {"file_vectors_model_id_decide", "file_vectors_model_id_backfill"} & set(
        _meta(legacy_db)
    )
