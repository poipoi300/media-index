"""Upgrading an older index must not rewrite its file vectors while init holds the write lock.

Every ``file_vectors`` row carries an ~8 KB vector blob, so an UPDATE that touches every row
rewrites the whole table (85 MB of WAL for a real 9,655-row index) while ``_init_schema``
holds ``BEGIN IMMEDIATE``, and other openers give up after ``busy_timeout`` (#72). The
fixtures here log each row an UPDATE touches through a trigger, so the tests count rewrites
instead of timing them.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from collections import defaultdict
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


def test_an_upgraded_index_opens_without_a_second_write_transaction(
    legacy_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once the backfills are done, opening takes the write lock for init alone; so does
    creating an index, which has nothing to backfill."""
    MediaIndexStore(legacy_db).close()

    def no_write_transaction(self: MediaIndexStore) -> None:
        raise AssertionError("opened a write transaction with no backfill pending")

    monkeypatch.setattr(MediaIndexStore, "_write_transaction", no_write_transaction)
    MediaIndexStore(legacy_db).close()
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
