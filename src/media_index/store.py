"""SQLite storage for indexed media vectors, ephemeral ad-hoc cache, and FTS5."""

from __future__ import annotations

import json
import math
import os
import sqlite3
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from media_index.audio import AUDIO_EXTENSIONS, VIDEO_EXTENSIONS
from media_index.documents import CODE_EXTENSIONS, DOCUMENT_EXTENSIONS, PDF_EXTENSIONS
from media_index.multivector import MultiVectorRecord

# store_meta key present until the spaces whose file_vectors rows take a model id are decided.
# A key of its own: builds from before it read the backfill key below as a {space: model} dict.
_MODEL_ID_DECIDE_KEY = "file_vectors_model_id_decide"
# store_meta key holding {space: model} pairs whose file_vectors rows still lack a model id.
_MODEL_ID_BACKFILL_KEY = "file_vectors_model_id_backfill"
# Rows filled per write transaction. Each rewrites its whole vector blob, as model_id comes
# after it. At load 40-74, 256 rows did 1.9-11 s of work under the write lock before COMMIT
# and 64 did at most 0.11-0.38 s, less than init or the index build (#93; see
# evals/results/model_id_fill_lock_v1.md).
_MODEL_ID_BACKFILL_CHUNK_ROWS = 64
# store_meta key holding the (path, layout_space_id) of the last file_vectors row whose
# unit_count is filled, JSON null before the first, until every row is.
_UNIT_COUNT_BACKFILL_KEY = "file_vectors_unit_count_backfill"
# file_vectors rows counted per write transaction, each rewritten when it has several units.
_UNIT_COUNT_BACKFILL_CHUNK_ROWS = 256
# store_meta key holding the transparency-check marking's cursor, as for unit_count, until
# every file vector's key is read.
_ALPHA_MARK_KEY = "file_vectors_alpha_unchecked_mark"
# file_vectors keys read per write transaction. A chunk writes only small mark rows, so the
# bound is how long it holds the lock: 2048 cold keys took at most 0.2-0.5 s at load 64-108,
# about as long as a model id fill chunk, and fewer chunks spend less time paused.
_ALPHA_MARK_CHUNK_ROWS = 2048
# store_meta key set to '1' once video file vectors pool their visual units alone.
_VIDEO_REPOOL_DONE_KEY = "video_visual_file_vectors_v1"
# store_meta key holding the video re-pool's cursor, as for unit_count, until file vectors are done.
_VIDEO_REPOOL_KEY = "video_visual_file_vectors_repool"
# Video rows re-pooled per write transaction; each reads its visual unit blobs.
_VIDEO_REPOOL_CHUNK_ROWS = 32
# File vector keys walked per write transaction, so the keys after the last video also commit
# in steps.
_VIDEO_REPOOL_SCAN_ROWS = 256
# store_meta key holding the (file_sha256, layout_space_id, extraction_key) of the last
# v2_variant_vectors row the video re-pool reached, JSON null before the first, from when the
# file vectors are re-pooled until the done key is set.
_VIDEO_VARIANT_REPOOL_KEY = "video_visual_variant_vectors_repool"
# Video variants re-pooled per write transaction; each reads its unit blobs.
_VIDEO_VARIANT_REPOOL_CHUNK_ROWS = 32
# Variant keys walked per write transaction, so a cache of other variants also commits in steps.
_VIDEO_VARIANT_REPOOL_SCAN_ROWS = 256
# store_meta key holding the (file_sha256, layout_space_id) of the last ephemeral_vectors row the
# eviction of ephemeral video vectors kept, JSON null before one, from when the variant cache is
# re-pooled until the done key is set. The variant cache's key stays until then too.
_VIDEO_EPHEMERAL_EVICT_KEY = "video_visual_ephemeral_vectors_evict"
# Ephemeral vectors walked per write transaction; the video ones among them are deleted.
_VIDEO_EPHEMERAL_EVICT_ROWS = 256
# The video re-pool's cursors, dropped together once its done key is set.
_VIDEO_REPOOL_CURSOR_KEYS = (
    _VIDEO_REPOOL_KEY,
    _VIDEO_VARIANT_REPOOL_KEY,
    _VIDEO_EPHEMERAL_EVICT_KEY,
)
# store_meta keys holding the key of the last ephemeral_vectors row, and of the last
# v2_variant_vectors row, that the eviction of image cache entries kept, JSON null before one,
# until each cache is walked. alpha_unchecked_vectors is created once both are, and older builds
# take that table to mean the caches are evicted.
_ALPHA_EPHEMERAL_EVICT_KEY = "alpha_image_ephemeral_vectors_evict"
_ALPHA_VARIANT_EVICT_KEY = "alpha_image_variant_vectors_evict"
_ALPHA_EVICT_CURSOR_KEYS = (_ALPHA_EPHEMERAL_EVICT_KEY, _ALPHA_VARIANT_EVICT_KEY)
# Cache rows walked per write transaction, as for ephemeral video vectors.
_ALPHA_EVICT_SCAN_ROWS = 256
# Image variants deleted per write transaction: each takes its units, which may each hold a
# multi-vector blob, as the video re-pool bounds the variants it rewrites.
_ALPHA_VARIANT_EVICT_ROWS = 32
# Seconds a backfill leaves the write lock free before each chunk: longer than the 100 ms that
# SQLite's busy handler sleeps between tries, so a writer waiting on the lock gets it.
_BACKFILL_PAUSE_S = 0.1

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".avif"}
)

SKIPPED_DIR_NAMES: frozenset[str] = frozenset(
    {
        "__pycache__",
        "node_modules",
        "target",
        "dist",
        "build",
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        ".cache",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
    }
)

SENSITIVE_EXACT_NAMES: frozenset[str] = frozenset(
    {
        ".env",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
        "authorized_keys",
        "known_hosts",
        "credentials.json",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
        ".netrc",
        ".npmrc",
        ".pypirc",
    }
)

SENSITIVE_EXTENSIONS: frozenset[str] = frozenset(
    {".pem", ".key", ".p12", ".pfx", ".kdbx", ".jks", ".keystore"}
)


def is_skipped_dir(path: Path) -> bool:
    """Return True for hidden directories and standard cache/build directories."""
    name = path.name
    return name.startswith(".") or name in SKIPPED_DIR_NAMES


def is_sensitive_or_hidden_file(path: Path) -> bool:
    """Return True for hidden files or key/credential artifacts."""
    name = path.name
    lower = name.lower()
    if name.startswith(".") or lower in SENSITIVE_EXACT_NAMES:
        return True
    if path.suffix.lower() in SENSITIVE_EXTENSIONS:
        return True
    return any(tok in lower for tok in ("secret", "credential", "private_key", "token."))


def is_supported_image(path: Path) -> bool:
    """Return True if path is a non-sensitive supported image file."""
    if is_sensitive_or_hidden_file(path):
        return False
    return path.suffix.lower() in IMAGE_EXTENSIONS


def classify_file_kind(path: Path, *, include_code: bool = False) -> str | None:
    """Return the media-index file kind for a safe regular file, or None if skipped."""
    if is_sensitive_or_hidden_file(path):
        return None
    suffix = path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in PDF_EXTENSIONS:
        return "pdf"
    if suffix in DOCUMENT_EXTENSIONS:
        return "document"
    if suffix in AUDIO_EXTENSIONS:
        return "audio"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    if include_code and suffix in CODE_EXTENSIONS:
        return "code"
    return None


def _build_root_filter_sql(roots: Sequence[str]) -> tuple[str, list[object]]:
    """Build literal, case-sensitive path-component containment predicates."""
    checks: list[str] = []
    params: list[object] = []
    sep = os.sep
    for raw in roots:
        norm = str(Path(raw).expanduser().resolve())
        prefix = norm if norm.endswith(sep) else norm + sep
        checks.append("(f.root_path = ? OR f.path = ? OR substr(f.path, 1, ?) = ?)")
        params.extend([norm, norm, len(prefix), prefix])
    return "(" + " OR ".join(checks) + ")", params


def _parse_box_json(raw: str | None) -> tuple[float, float, float, float] | None:
    """A unit's stored box, or ``None`` when it has none or it is not a 4-element list."""
    if not raw:
        return None
    parsed = json.loads(raw)
    if isinstance(parsed, list) and len(parsed) == 4:
        return (float(parsed[0]), float(parsed[1]), float(parsed[2]), float(parsed[3]))
    return None


@dataclass(frozen=True, slots=True)
class IndexedFileMeta:
    """Per-layout metadata needed for incremental skip checks."""

    path: str
    size: int
    mtime_ns: int
    file_sha256: str
    layout_space_id: str
    pipeline_sig: str = ""


@dataclass(frozen=True, slots=True)
class IndexedMediaFileRow:
    """Stored file + vector metadata for offline enrichment passes."""

    path: str
    root_path: str
    size: int
    mtime_ns: int
    file_sha256: str
    kind: str
    width: int | None
    height: int | None
    layout_space_id: str
    pipeline_sig: str
    extraction_key: str
    decode_fallback: bool
    updated_at: float
    indexed_at: float


@dataclass(frozen=True, slots=True)
class FailedFileMeta:
    """Per-layout failure record for unreadable or undecodable files."""

    path: str
    root_path: str
    size: int
    mtime_ns: int
    layout_space_id: str
    error: str
    pipeline_sig: str = ""


@dataclass(frozen=True, slots=True)
class VectorRow:
    """One stored file vector row."""

    path: str
    root_path: str
    kind: str
    layout_space_id: str
    vector: np.ndarray
    updated_at: float = 0.0
    source_sha256: str = ""
    unit_count: int = 1


@dataclass(frozen=True, slots=True)
class IndexedFileWrite:
    """One validated file+vector+units write bundled into a batched SQLite transaction."""

    path: str
    root_path: str
    size: int
    mtime_ns: int
    digest: str
    kind: str
    width: int | None
    height: int | None
    layout_space_id: str
    vector: np.ndarray
    units: Sequence[UnitRecord] = ()
    model_id: str = ""
    representation: str = "single_vector"
    validate_before_write: Callable[[], bool] | None = None
    pipeline_sig: str = ""
    extraction_key: str = ""
    decode_fallback: bool = False


@dataclass(frozen=True, slots=True)
class FolderConfig:
    """Registered folder root configuration."""

    root_path: str
    excludes: tuple[str, ...] = ()
    include_code: bool = False
    deepseek_ocr: bool = False


@dataclass(frozen=True, slots=True)
class UnitRecord:
    """One searchable file unit (page, stretch, audio window, video segment, or image OCR)."""

    unit_id: str
    kind: str
    unit_index: int
    page: int | None = None
    box: tuple[float, float, float, float] | None = None
    start_sec: float | None = None
    end_sec: float | None = None
    char_start: int | None = None
    char_end: int | None = None
    text: str = ""
    transcript: str = ""
    features_json: str | None = None
    caption: str = ""
    vector: np.ndarray | None = None
    multi_vector: MultiVectorRecord | None = None


@dataclass(frozen=True, slots=True)
class UnitVectorRow:
    """One stored unit with location metadata and retrieval vector(s)."""

    unit_id: str
    path: str
    root_path: str
    kind: str
    page: int | None
    box: tuple[float, float, float, float] | None
    start_sec: float | None
    end_sec: float | None
    text: str
    transcript: str
    caption: str
    layout_space_id: str
    model_id: str
    representation: str
    dim: int
    vector: np.ndarray | None
    multi_vector_blob: bytes | None


@dataclass(frozen=True, slots=True)
class UnitScoringRow:
    """One stored unit with what ranking it needs: its vectors and location.

    Its text is left out, as a search reads that only for the hits it returns.
    """

    unit_id: str
    path: str
    kind: str
    page: int | None
    box: tuple[float, float, float, float] | None
    start_sec: float | None
    end_sec: float | None
    dim: int
    vector: np.ndarray | None
    multi_vector_blob: bytes | None


@dataclass(frozen=True, slots=True)
class ThroughputRate:
    """Persisted EWMA indexing throughput for one ``(pipeline_key, device, kind)`` slice."""

    pipeline_key: str
    device: str
    kind: str
    bytes_per_sec: float | None
    files_per_sec: float | None
    sample_files: int = 0
    sample_bytes: int = 0
    updated_at: float = 0.0


@dataclass(frozen=True, slots=True)
class ThroughputRateDelta:
    """Associative EWMA observation delta for flush-invariant atomic SQLite merging.

    Each valid observation ``x`` updates ``init`` (the seed EWMA if no DB row exists yet),
    ``decay *= (1 - alpha)``, and ``num = (1 - alpha) * num + alpha * x``. Merging onto an
    existing DB value ``db_val`` via ``decay * db_val + num`` produces the exact same EWMA
    regardless of how observations are grouped across flushes.
    """

    pipeline_key: str
    device: str
    kind: str
    bps_init: float | None = None
    bps_decay: float = 1.0
    bps_num: float = 0.0
    fps_init: float | None = None
    fps_decay: float = 1.0
    fps_num: float = 0.0
    sample_files: int = 0
    sample_bytes: int = 0


@dataclass(frozen=True, slots=True)
class FtsUnitHit:
    """One FTS5/exact-filename hit with optional location and highlighted passage snippet."""

    unit_id: str | None
    path: str
    kind: str
    score: float
    page: int | None
    box: tuple[float, float, float, float] | None
    time_range: tuple[float, float] | None
    snippet: str


class MediaIndexStore:
    """Single-file SQLite store with WAL mode, vectors, ephemeral cache, and FTS5.

    Each write helper begins and ends a transaction of its own. Called while one is already
    open on the store's connection, it raises :class:`RuntimeError` before doing anything,
    whatever its arguments, and leaves that transaction open and untouched: committing it
    would make a caller's pending writes permanent behind its back.

    Every writer of ``indexed_at`` or ``failed_at`` must go through these helpers. The ones
    that write those columns stamp them only once they hold SQLite's write lock (see
    :meth:`write_cutoff`), which is what lets a prune tell a row written after its cutoff
    from one written before. A writer that stamps its own time before taking the lock can
    have the prune forget a row it commits after the cutoff.

    The store's own connection is used on the daemon's event loop only. A read that should
    not hold up the loop runs on another thread through :meth:`read_view`, which reads on a
    connection of its own: through the shared one it could land inside a write transaction
    the loop has open and see its uncommitted rows.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._bind(
            sqlite3.connect(
                str(db_path),
                timeout=30.0,
                check_same_thread=False,
            )
        )
        self._enable_wal_with_retry()
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._init_schema()
        self._finish_backfills()
        row = self._conn.execute("SELECT MAX(updated_at) AS max_ts FROM file_vectors").fetchone()
        if row is not None and row["max_ts"] is not None:
            self._last_write_ts = float(row["max_ts"])

    def _bind(self, conn: sqlite3.Connection) -> None:
        """Set every per-connection attribute, for a store and for a :meth:`read_view`."""
        self._conn = conn
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA busy_timeout=30000")
        self._last_write_ts = 0.0

    @contextmanager
    def read_view(self) -> Iterator[MediaIndexStore]:
        """A read-only store over the committed data, on a connection of its own.

        Every read through the view sees one snapshot: the data committed when its first read
        ran. The view is for the thread that opened it, so a read can run off the event loop
        without touching the store's own connection. Its write helpers raise, and it is
        closed when the block ends.
        """
        view = object.__new__(MediaIndexStore)
        view.db_path = self.db_path
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        try:
            view._bind(conn)
            conn.execute("PRAGMA query_only=ON")
            conn.execute("BEGIN")
            try:
                yield view
            finally:
                conn.execute("ROLLBACK")
        finally:
            conn.close()

    def _monotonic_write_time(self) -> float:
        """Strictly increasing timestamp across restarts, clock steps, and writers."""
        now = time.time()
        row = self._conn.execute("SELECT MAX(updated_at) AS max_ts FROM file_vectors").fetchone()
        db_max = float(row["max_ts"]) if row is not None and row["max_ts"] is not None else 0.0
        floor = max(self._last_write_ts, db_max)
        if now <= floor:
            now = floor + 1e-6
        self._last_write_ts = now
        return now

    def vector_generation(self) -> int:
        """Monotonic counter bumped whenever indexed files are pruned or removed."""
        row = self._conn.execute(
            "SELECT value FROM store_meta WHERE key = 'vector_generation'"
        ).fetchone()
        return int(row["value"]) if row is not None else 0

    def _bump_vector_generation_in_tx(self) -> None:
        # Cached path lists must not outlive removal from the index.
        self._conn.execute("DELETE FROM manifold_layouts")
        self._conn.execute(
            """
            INSERT INTO store_meta(key, value) VALUES ('vector_generation', '1')
            ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT)
            """
        )

    def _enable_wal_with_retry(self, timeout_s: float = 10.0) -> None:
        """Enable WAL journal mode, retrying transient lock errors during concurrent startup."""
        deadline = time.monotonic() + timeout_s
        delay = 0.005
        while True:
            try:
                self._conn.execute("PRAGMA journal_mode=WAL")
                return
            except sqlite3.OperationalError as exc:
                msg = str(exc).lower()
                if ("locked" in msg or "busy" in msg) and time.monotonic() < deadline:
                    time.sleep(delay)
                    delay = min(delay * 1.5, 0.05)
                    continue
                raise

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def _refuse_open_transaction(self) -> None:
        """Raise before a write helper would begin its own transaction inside an open one.

        Setting ``isolation_level`` to ``None`` or leaving ``with self._conn`` commits whatever
        transaction the connection holds, so each helper must start outside one."""
        if self._conn.in_transaction:
            raise RuntimeError(
                "MediaIndexStore write helpers own their transaction and cannot run inside an "
                "open transaction on the store's connection; commit or roll it back first"
            )

    @contextmanager
    def _write_transaction(self) -> Iterator[float]:
        """A transaction that holds SQLite's write lock from its start, committed when the block
        ends and rolled back when it raises. Yields ``time.time()`` read once the lock is held:
        the stamp its rows carry (see :meth:`write_cutoff`)."""
        self._refuse_open_transaction()
        prev_isolation = self._conn.isolation_level
        self._conn.isolation_level = None
        try:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._monotonic_write_time()
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        finally:
            self._conn.isolation_level = prev_isolation

    def _init_schema(self) -> None:
        """Create and migrate the schema in one transaction that holds the write lock.

        Other openers wait on it for at most ``busy_timeout``, so a migration here must not
        read or rewrite ``file_vectors`` or ``unit_vectors`` rows, each carrying a vector blob,
        in proportion to the table, nor even their keys alone: the tables grow with the index.
        A per-row fill belongs after init, in short transactions (see
        :meth:`_finish_backfills`). The one exception copies the marks of the column-era
        ``alpha_unchecked`` through its partial index (see :meth:`_migrate_alpha_unchecked`).
        """
        prev_isolation = self._conn.isolation_level
        self._conn.isolation_level = None
        try:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS folders (
                        root_path TEXT PRIMARY KEY,
                        excludes_json TEXT NOT NULL DEFAULT '[]',
                        include_code INTEGER NOT NULL DEFAULT 0,
                        deepseek_ocr INTEGER NOT NULL DEFAULT 0,
                        added_at REAL NOT NULL
                    )
                    """
                )
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS files (
                        path TEXT PRIMARY KEY,
                        root_path TEXT NOT NULL,
                        filename_cf TEXT NOT NULL DEFAULT '',
                        stem_cf TEXT NOT NULL DEFAULT '',
                        size INTEGER NOT NULL,
                        mtime_ns INTEGER NOT NULL,
                        file_sha256 TEXT NOT NULL,
                        kind TEXT NOT NULL,
                        width INTEGER,
                        height INTEGER,
                        indexed_at REAL NOT NULL
                    )
                    """
                )
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS file_vectors (
                        path TEXT NOT NULL,
                        layout_space_id TEXT NOT NULL,
                        source_size INTEGER NOT NULL,
                        source_mtime_ns INTEGER NOT NULL,
                        source_sha256 TEXT NOT NULL,
                        dim INTEGER NOT NULL,
                        vector_blob BLOB NOT NULL,
                        updated_at REAL NOT NULL,
                        pipeline_sig TEXT NOT NULL DEFAULT '',
                        extraction_key TEXT NOT NULL DEFAULT '',
                        decode_fallback INTEGER NOT NULL DEFAULT 0,
                        unit_count INTEGER NOT NULL DEFAULT 1,
                        -- NULL, not '', when unknown: the model index then holds known ids only.
                        model_id TEXT,
                        PRIMARY KEY (path, layout_space_id),
                        FOREIGN KEY (path) REFERENCES files(path) ON DELETE CASCADE
                    )
                    """
                )
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS manifold_layouts (
                        cache_key TEXT PRIMARY KEY,
                        method TEXT NOT NULL,
                        space_weights_json TEXT NOT NULL,
                        params_json TEXT NOT NULL,
                        catalog_digest TEXT NOT NULL,
                        path_count INTEGER NOT NULL,
                        paths_json TEXT NOT NULL,
                        coords_blob BLOB NOT NULL,
                        scale_p98 REAL NOT NULL,
                        fit_seconds REAL NOT NULL,
                        updated_at REAL NOT NULL
                    )
                    """
                )
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS ephemeral_vectors (
                        file_sha256 TEXT NOT NULL,
                        layout_space_id TEXT NOT NULL,
                        dim INTEGER NOT NULL,
                        vector_blob BLOB NOT NULL,
                        created_at REAL NOT NULL,
                        unit_count INTEGER NOT NULL DEFAULT 1,
                        PRIMARY KEY (file_sha256, layout_space_id)
                    )
                    """
                )
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS file_failures (
                        path TEXT NOT NULL,
                        root_path TEXT NOT NULL,
                        layout_space_id TEXT NOT NULL,
                        source_size INTEGER NOT NULL,
                        source_mtime_ns INTEGER NOT NULL,
                        error TEXT NOT NULL,
                        failed_at REAL NOT NULL,
                        pipeline_sig TEXT NOT NULL DEFAULT '',
                        PRIMARY KEY (path, layout_space_id)
                    )
                    """
                )
                self._conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS fts_files USING fts5(
                        path UNINDEXED,
                        filename,
                        stem,
                        tokenize = 'unicode61'
                    )
                    """
                )
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS units (
                        unit_id TEXT PRIMARY KEY,
                        path TEXT NOT NULL,
                        root_path TEXT NOT NULL,
                        kind TEXT NOT NULL,
                        unit_index INTEGER NOT NULL,
                        page INTEGER,
                        box_json TEXT,
                        start_sec REAL,
                        end_sec REAL,
                        char_start INTEGER,
                        char_end INTEGER,
                        text TEXT NOT NULL DEFAULT '',
                        transcript TEXT NOT NULL DEFAULT '',
                        features_json TEXT,
                        caption TEXT NOT NULL DEFAULT '',
                        source_size INTEGER NOT NULL,
                        source_mtime_ns INTEGER NOT NULL,
                        source_sha256 TEXT NOT NULL,
                        extraction_key TEXT NOT NULL DEFAULT '',
                        updated_at REAL NOT NULL,
                        FOREIGN KEY (path) REFERENCES files(path) ON DELETE CASCADE
                    )
                    """
                )
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS unit_vectors (
                        unit_id TEXT NOT NULL,
                        path TEXT NOT NULL,
                        layout_space_id TEXT NOT NULL,
                        model_id TEXT NOT NULL,
                        representation TEXT NOT NULL,
                        dim INTEGER NOT NULL,
                        vector_blob BLOB,
                        multi_vector_blob BLOB,
                        updated_at REAL NOT NULL,
                        PRIMARY KEY (unit_id, layout_space_id),
                        FOREIGN KEY (unit_id) REFERENCES units(unit_id) ON DELETE CASCADE
                    )
                    """
                )
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS v2_variant_vectors (
                        file_sha256 TEXT NOT NULL,
                        layout_space_id TEXT NOT NULL,
                        extraction_key TEXT NOT NULL,
                        dim INTEGER NOT NULL,
                        vector_blob BLOB NOT NULL,
                        unit_count INTEGER NOT NULL,
                        decode_fallback INTEGER NOT NULL DEFAULT 0,
                        updated_at REAL NOT NULL,
                        PRIMARY KEY (file_sha256, layout_space_id, extraction_key)
                    )
                    """
                )
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS v2_variant_units (
                        file_sha256 TEXT NOT NULL,
                        layout_space_id TEXT NOT NULL,
                        extraction_key TEXT NOT NULL,
                        unit_index INTEGER NOT NULL,
                        unit_json TEXT NOT NULL,
                        dim INTEGER NOT NULL,
                        vector_blob BLOB,
                        multi_vector_blob BLOB,
                        PRIMARY KEY (file_sha256, layout_space_id, extraction_key, unit_index),
                        FOREIGN KEY (file_sha256, layout_space_id, extraction_key)
                            REFERENCES v2_variant_vectors(
                                file_sha256, layout_space_id, extraction_key
                            )
                            ON DELETE CASCADE
                    )
                    """
                )
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS store_meta (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    )
                    """
                )
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS throughput_rates (
                        pipeline_key TEXT NOT NULL,
                        device TEXT NOT NULL,
                        kind TEXT NOT NULL,
                        bytes_per_sec REAL,
                        files_per_sec REAL,
                        sample_files INTEGER NOT NULL DEFAULT 0,
                        sample_bytes INTEGER NOT NULL DEFAULT 0,
                        updated_at REAL NOT NULL,
                        PRIMARY KEY (pipeline_key, device, kind)
                    )
                    """
                )
                self._conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS fts_units USING fts5(
                        unit_id UNINDEXED,
                        path UNINDEXED,
                        filename,
                        text,
                        transcript,
                        caption,
                        tokenize = 'unicode61'
                    )
                    """
                )
                self._migrate_folders_columns()
                self._migrate_files_casefold_columns()
                self._migrate_pipeline_sig_columns()
                self._migrate_file_vectors_provenance_columns()
                self._migrate_file_vectors_model_id()
                self._migrate_units_provenance_columns()
                self._migrate_ephemeral_unit_count_column()
                self._migrate_video_visual_file_vectors()
                self._migrate_alpha_unchecked()
                self._migrate_retry_image_decode_failures()
                self._conn.execute("CREATE INDEX IF NOT EXISTS idx_files_root ON files(root_path)")
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_files_name_cf ON files(filename_cf)"
                )
                self._conn.execute("CREATE INDEX IF NOT EXISTS idx_files_stem_cf ON files(stem_cf)")
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_vectors_space ON file_vectors(layout_space_id)"
                )
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_vectors_space_updated "
                    "ON file_vectors(layout_space_id, updated_at)"
                )
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_vectors_updated ON file_vectors(updated_at)"
                )
                # idx_vectors_space_model: see _migrate_file_vectors_model_id.
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_failures_root ON file_failures(root_path)"
                )
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_failures_space "
                    "ON file_failures(layout_space_id)"
                )
                self._conn.execute("CREATE INDEX IF NOT EXISTS idx_units_path ON units(path)")
                self._conn.execute("CREATE INDEX IF NOT EXISTS idx_units_root ON units(root_path)")
                self._conn.execute("CREATE INDEX IF NOT EXISTS idx_units_kind ON units(kind)")
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_unit_vectors_space "
                    "ON unit_vectors(layout_space_id)"
                )
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_unit_vectors_path ON unit_vectors(path)"
                )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        finally:
            self._conn.isolation_level = prev_isolation

    def _migrate_folders_columns(self) -> None:
        """Add opt-in code/deepseek folder columns on legacy databases."""
        cols = {
            str(row["name"]) for row in self._conn.execute("PRAGMA table_info(folders)").fetchall()
        }
        if "include_code" not in cols:
            self._conn.execute(
                "ALTER TABLE folders ADD COLUMN include_code INTEGER NOT NULL DEFAULT 0"
            )
        if "deepseek_ocr" not in cols:
            self._conn.execute(
                "ALTER TABLE folders ADD COLUMN deepseek_ocr INTEGER NOT NULL DEFAULT 0"
            )

    def _migrate_pipeline_sig_columns(self) -> None:
        """Add the pipeline signature to legacy freshness tables (empty: rebuilt on change)."""
        for table in ("file_vectors", "file_failures"):
            cols = {
                str(row["name"])
                for row in self._conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
            if "pipeline_sig" not in cols:
                self._conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN pipeline_sig TEXT NOT NULL DEFAULT ''"
                )

    def _migrate_file_vectors_provenance_columns(self) -> None:
        """Add extraction_key and decode_fallback provenance columns on legacy databases."""
        cols = {
            str(row["name"])
            for row in self._conn.execute("PRAGMA table_info(file_vectors)").fetchall()
        }
        if "extraction_key" not in cols:
            self._conn.execute(
                "ALTER TABLE file_vectors ADD COLUMN extraction_key TEXT NOT NULL DEFAULT ''"
            )
        if "decode_fallback" not in cols:
            self._conn.execute(
                "ALTER TABLE file_vectors ADD COLUMN decode_fallback INTEGER NOT NULL DEFAULT 0"
            )

        if "unit_count" not in cols:
            # Counting scans unit_vectors and rewrites each row with several units: it runs
            # after init, in short transactions (see _fill_unit_count_chunk).
            self._conn.execute(
                "ALTER TABLE file_vectors ADD COLUMN unit_count INTEGER NOT NULL DEFAULT 1"
            )
            self._conn.execute(
                "INSERT INTO store_meta(key, value) VALUES (?, 'null')",
                (_UNIT_COUNT_BACKFILL_KEY,),
            )

    def _migrate_file_vectors_model_id(self) -> None:
        """Add ``file_vectors.model_id``, filled in for each space its unit records name.

        A space is keyed by its model (``"{model_id}:..."``), so when a space's unit records
        agree on one model and the space id starts with it, every row of the space takes it.
        The rest stay NULL, unknown: a space persisted through ``embed_images`` alone, one
        whose records disagree, or one whose records name a model the space id does not start
        with, as a hybrid wrote into its layout backend's space before it had one of its own.

        Deciding reads every unit record and filling a row rewrites its vector blob, so doing
        either here would hold the init write lock in proportion to the tables (85 MB of WAL
        for the 9,655 rows of a 313 MB index). Init only records that the spaces are to be
        decided; :meth:`_fill_model_id_chunk` decides them without the lock and fills them in
        short transactions after init commits. Building the (space, model) index reads every
        row too, so while the spaces are to be decided it waits for the deciding transaction
        (see :meth:`_decide_model_id_spaces`). An older build opened meanwhile builds it in its
        own init.
        """
        cols = {
            str(row["name"])
            for row in self._conn.execute("PRAGMA table_info(file_vectors)").fetchall()
        }
        if "model_id" not in cols:
            self._conn.execute("ALTER TABLE file_vectors ADD COLUMN model_id TEXT")
            self._conn.execute(
                "INSERT INTO store_meta(key, value) VALUES (?, '1')", (_MODEL_ID_DECIDE_KEY,)
            )
        elif not self._conn.execute(
            "SELECT 1 FROM store_meta WHERE key = ?", (_MODEL_ID_DECIDE_KEY,)
        ).fetchone():
            self._create_model_id_index()

    def _create_model_id_index(self) -> None:
        # Index before filling: a filled row stores its model_id after the vector blob, so
        # indexing afterwards reads every row's blob (seconds per 10k rows, not milliseconds).
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_vectors_space_model "
            "ON file_vectors(layout_space_id, model_id)"
        )

    def _decide_model_id_spaces(self) -> bool:
        """Record the spaces whose unit records agree on one model their id starts with, and
        return whether any space is queued for the fill, by this opener or another.

        The read scans every unit record, so it runs outside any transaction: in WAL mode a
        reader holds no lock a writer waits on. The write that follows builds the (space,
        model) index the fill picks rows through and records the result only if no other opener
        has recorded one since. The build still holds the write lock for a time that grows with
        ``file_vectors``, but in a transaction of its own rather than on top of init's
        migrations and its first write's fsync of a fresh WAL header.
        """
        spaces = self._conn.execute("""
            SELECT layout_space_id, MIN(model_id) AS model_id FROM unit_vectors
            WHERE model_id!='' GROUP BY layout_space_id HAVING COUNT(DISTINCT model_id)=1
        """).fetchall()
        pending = {
            str(row["layout_space_id"]): str(row["model_id"])
            for row in spaces
            if str(row["layout_space_id"]).startswith(f"{row['model_id']}:")
        }
        with self._write_transaction():
            self._create_model_id_index()
            decided = self._conn.execute(
                "DELETE FROM store_meta WHERE key = ?", (_MODEL_ID_DECIDE_KEY,)
            ).rowcount
            if decided and pending:
                self._conn.execute(
                    "INSERT INTO store_meta(key, value) VALUES (?, ?)",
                    (_MODEL_ID_BACKFILL_KEY, json.dumps(pending, sort_keys=True)),
                )
            return bool(
                self._conn.execute(
                    "SELECT 1 FROM store_meta WHERE key = ?", (_MODEL_ID_BACKFILL_KEY,)
                ).fetchone()
            )

    def _finish_backfills(self) -> None:
        """Run the fills init left, one chunk per write transaction, before the store is used.

        Each fill keeps its progress in ``store_meta``, so a store closed part way resumes on
        its next open, and stores opened together share the work without repeating a row.
        Every opener drains them before its constructor returns, so nothing reads or writes a
        half-filled index. The unit_count fill depends on this: units are shared across
        spaces, so a re-index that ran before a row's units were counted would replace the
        units the count is taken from.
        """
        fills: dict[str, Callable[[], bool]] = {
            # Deciding the spaces queues their fill, which the same method goes on to drain.
            _MODEL_ID_DECIDE_KEY: self._fill_model_id_chunk,
            _MODEL_ID_BACKFILL_KEY: self._fill_model_id_chunk,
            # The eviction's last chunk queues the marking, which runs next.
            _ALPHA_EPHEMERAL_EVICT_KEY: self._evict_image_caches_chunk,
            _ALPHA_VARIANT_EVICT_KEY: self._evict_image_caches_chunk,
            _ALPHA_MARK_KEY: self._mark_alpha_unchecked_chunk,
            _UNIT_COUNT_BACKFILL_KEY: self._fill_unit_count_chunk,
            # The file vectors' last chunk queues the variant cache, whose last chunk queues the
            # eviction of ephemeral video vectors beside its own key; the method drains them all.
            _VIDEO_REPOOL_KEY: self._repool_video_chunk,
            _VIDEO_VARIANT_REPOOL_KEY: self._repool_video_chunk,
        }
        # Most opens find nothing to fill: check without taking the write lock, and just before
        # each fill, as an earlier one may queue it. Pause before every chunk, the first
        # included: init's transaction or another fill's last chunk has just committed.
        for key, fill_chunk in fills.items():
            if self._conn.execute("SELECT 1 FROM store_meta WHERE key = ?", (key,)).fetchone():
                time.sleep(_BACKFILL_PAUSE_S)
                while fill_chunk():
                    time.sleep(_BACKFILL_PAUSE_S)

    def _file_vector_cursor(self, key: str) -> tuple[str, list[str]] | None:
        """Read a cursor fill's ``store_meta`` entry: ``None`` once the fill is done, else a
        condition on ``v`` that keeps the rows after its last key, with its parameters."""
        row = self._conn.execute("SELECT value FROM store_meta WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        after: list[str] | None = json.loads(str(row["value"]))
        if after is None:
            return "1", []
        return "(v.path, v.layout_space_id) > (?, ?)", after

    def _advance_file_vector_cursor(self, key: str, last: sqlite3.Row | None) -> None:
        """Store the last ``file_vectors`` row a cursor fill reached; ``None`` ends the fill."""
        if last is None:
            self._conn.execute("DELETE FROM store_meta WHERE key = ?", (key,))
        else:
            self._conn.execute(
                "UPDATE store_meta SET value = ? WHERE key = ?",
                (json.dumps([last["path"], last["layout_space_id"]]), key),
            )

    def _fill_model_id_chunk(self) -> bool:
        """Fill up to ``_MODEL_ID_BACKFILL_CHUNK_ROWS`` rows of one pending space.

        Returns whether rows may remain. Until the spaces are decided, a call decides them
        instead (see :meth:`_decide_model_id_spaces`). Rows are picked through the (space,
        model) index, without reading their blobs; ``updated_at`` stays, so clients refetch
        nothing.
        """
        if self._conn.execute(
            "SELECT 1 FROM store_meta WHERE key = ?", (_MODEL_ID_DECIDE_KEY,)
        ).fetchone():
            return self._decide_model_id_spaces()
        with self._write_transaction():
            row = self._conn.execute(
                "SELECT value FROM store_meta WHERE key = ?", (_MODEL_ID_BACKFILL_KEY,)
            ).fetchone()
            if row is None:
                return False
            pending: dict[str, str] = json.loads(str(row["value"]))
            space = min(pending)
            filled = self._conn.execute(
                """
                UPDATE file_vectors SET model_id = ? WHERE rowid IN (
                    SELECT rowid FROM file_vectors
                    WHERE layout_space_id = ? AND model_id IS NULL LIMIT ?
                )
                """,
                (pending[space], space, _MODEL_ID_BACKFILL_CHUNK_ROWS),
            ).rowcount
            if filled < _MODEL_ID_BACKFILL_CHUNK_ROWS:
                del pending[space]
                if pending:
                    self._conn.execute(
                        "UPDATE store_meta SET value = ? WHERE key = ?",
                        (json.dumps(pending, sort_keys=True), _MODEL_ID_BACKFILL_KEY),
                    )
                else:
                    self._conn.execute(
                        "DELETE FROM store_meta WHERE key = ?", (_MODEL_ID_BACKFILL_KEY,)
                    )
            return bool(pending)

    def _fill_unit_count_chunk(self) -> bool:
        """Count the units of the next ``_UNIT_COUNT_BACKFILL_CHUNK_ROWS`` file vectors.

        Returns whether rows may remain. Keys come from the primary key index, without reading
        blobs. Rows with one unit or none keep the column's default of 1, as
        ``upsert_indexed_file`` stores them; ``updated_at`` stays, so clients refetch nothing.
        """
        with self._write_transaction():
            cursor = self._file_vector_cursor(_UNIT_COUNT_BACKFILL_KEY)
            if cursor is None:
                return False
            after, params = cursor
            keys = self._conn.execute(
                f"""
                SELECT v.path, v.layout_space_id FROM file_vectors AS v WHERE {after}
                ORDER BY v.path, v.layout_space_id LIMIT ?
                """,
                (*params, _UNIT_COUNT_BACKFILL_CHUNK_ROWS),
            ).fetchall()
            for key in keys:
                path, space = key["path"], key["layout_space_id"]
                n = int(
                    self._conn.execute(
                        "SELECT COUNT(*) FROM unit_vectors WHERE path = ? AND layout_space_id = ?",
                        (path, space),
                    ).fetchone()[0]
                )
                if n > 1:
                    self._conn.execute(
                        "UPDATE file_vectors SET unit_count = ? "
                        "WHERE path = ? AND layout_space_id = ?",
                        (n, path, space),
                    )
            more = len(keys) == _UNIT_COUNT_BACKFILL_CHUNK_ROWS
            self._advance_file_vector_cursor(_UNIT_COUNT_BACKFILL_KEY, keys[-1] if more else None)
            return more

    def _migrate_units_provenance_columns(self) -> None:
        """Add extraction_key provenance column on legacy units tables."""
        cols = {
            str(row["name"]) for row in self._conn.execute("PRAGMA table_info(units)").fetchall()
        }
        if "extraction_key" not in cols:
            self._conn.execute(
                "ALTER TABLE units ADD COLUMN extraction_key TEXT NOT NULL DEFAULT ''"
            )

    def _migrate_ephemeral_unit_count_column(self) -> None:
        """Add ``unit_count`` to legacy ``ephemeral_vectors`` tables."""
        cols = {
            str(row["name"])
            for row in self._conn.execute("PRAGMA table_info(ephemeral_vectors)").fetchall()
        }
        if "unit_count" not in cols:
            self._conn.execute(
                "ALTER TABLE ephemeral_vectors ADD COLUMN unit_count INTEGER NOT NULL DEFAULT 1"
            )

    @staticmethod
    def _pool_unit_blobs(
        blobs: Sequence[bytes], layout_space_id: str, expected_dim: int
    ) -> bytes | None:
        vecs: list[np.ndarray] = []
        for blob in blobs:
            arr = np.frombuffer(blob, dtype="<f4")
            if arr.size == expected_dim and np.isfinite(arr).all():
                vecs.append(arr)
        if not vecs:
            return None
        mat = np.stack(vecs, axis=0).astype(np.float32, copy=False)
        pooled = mat.max(axis=0) if layout_space_id.endswith(":max") else mat.mean(axis=0)
        norm = float(np.linalg.norm(pooled))
        if norm > 1e-12:
            pooled = (pooled / norm).astype(np.float32, copy=False)
        return pooled.astype("<f4", copy=False).tobytes()

    def _migrate_video_visual_file_vectors(self) -> None:
        """Record, once, that video file vectors must be re-pooled from their visual units.

        Earlier versions pooled ``#vaudio=`` text-description units into video file-level
        vectors alongside visual ``#vseg=`` units. Re-pooling reads each video's unit vectors
        and rewrites its file vector, so it runs after init, in short transactions (see
        :meth:`_repool_video_chunk`), and marks itself done only when finished. A new index
        has nothing to re-pool.
        """
        if self._drop_video_repool_cursors_if_done():
            return
        if self._conn.execute(
            "SELECT 1 FROM store_meta WHERE key = ?", (_VIDEO_VARIANT_REPOOL_KEY,)
        ).fetchone():
            return  # the file vectors are re-pooled; the rest is under way
        if any(
            self._conn.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone()
            for table in ("file_vectors", "v2_variant_vectors", "ephemeral_vectors")
        ):
            self._conn.execute(
                "INSERT OR IGNORE INTO store_meta(key, value) VALUES (?, 'null')",
                (_VIDEO_REPOOL_KEY,),
            )
        else:
            self._conn.execute(
                "INSERT OR REPLACE INTO store_meta(key, value) VALUES (?, '1')",
                (_VIDEO_REPOOL_DONE_KEY,),
            )

    def _drop_video_repool_cursors_if_done(self) -> bool:
        """Drop the video re-pool's cursors if its done key is set, and return whether it is.

        Builds from before these cursors re-pool in one go and set the done key, leaving behind
        a cursor that would otherwise run again.
        """
        done = self._conn.execute(
            "SELECT value FROM store_meta WHERE key = ?", (_VIDEO_REPOOL_DONE_KEY,)
        ).fetchone()
        if done is None or str(done["value"]) != "1":
            return False
        placeholders = ", ".join("?" * len(_VIDEO_REPOOL_CURSOR_KEYS))
        self._conn.execute(
            f"DELETE FROM store_meta WHERE key IN ({placeholders})", _VIDEO_REPOOL_CURSOR_KEYS
        )
        return True

    def _rowid_after(self, meta_key: str, table: str, key_columns: tuple[str, ...]) -> int | None:
        """Read a rowid cursor's ``store_meta`` entry: ``None`` without one, else the rowid the
        walk goes on after, 0 before the first.

        The entry keeps the key of a row, JSON null before one, and the row's rowid is looked up
        again by that key, so a ``VACUUM`` that renumbers rows keeps the place. If the row is
        gone, the walk starts over at 0.
        """
        row = self._conn.execute(
            "SELECT value FROM store_meta WHERE key = ?", (meta_key,)
        ).fetchone()
        if row is None:
            return None
        key: list[str] | None = json.loads(str(row["value"]))
        if key is None:
            return 0
        found = self._conn.execute(
            f"SELECT rowid FROM {table} WHERE "
            + " AND ".join(f"{column} = ?" for column in key_columns),
            key,
        ).fetchone()
        return 0 if found is None else int(found["rowid"])

    def _repool_video_chunk(self) -> bool:
        """Re-pool the next chunk of legacy video vectors from their visual units.

        Re-pooling from stored visual unit vectors upgrades an index without re-decoding videos
        or re-running ASR/captioning. Re-pooled rows take the chunk's ``updated_at`` and bump
        ``vector_generation``, so incremental clients and cached manifolds refresh. Chunks walk
        the file vectors first (see :meth:`_repool_video_files_in_tx`), then the protocol v2
        variant cache (see :meth:`_repool_video_variants_in_tx`), then the ephemeral vectors
        (see :meth:`_evict_ephemeral_videos_in_tx`), each under a cursor of its own that the
        one before queues. Returns whether rows may remain.
        """
        with self._write_transaction() as now:
            if self._drop_video_repool_cursors_if_done():
                return False  # an older build, opened meanwhile, finished the rest in one go
            cursor = self._file_vector_cursor(_VIDEO_REPOOL_KEY)
            if cursor is not None:
                changed, more = self._repool_video_files_in_tx(now, *cursor)
            # The variant cache's cursor stays beside the eviction's until the eviction ends.
            elif self._conn.execute(
                "SELECT 1 FROM store_meta WHERE key = ?", (_VIDEO_EPHEMERAL_EVICT_KEY,)
            ).fetchone():
                changed, more = self._evict_ephemeral_videos_in_tx()
            else:
                changed, more = self._repool_video_variants_in_tx(now)
            if changed:
                self._bump_vector_generation_in_tx()
            return more

    def _repool_video_files_in_tx(
        self, now: float, after: str, params: list[str]
    ) -> tuple[bool, bool]:
        """Re-pool the next chunk of video file vectors that pooled ``#vaudio=`` units.

        A chunk walks at most ``_VIDEO_REPOOL_SCAN_ROWS`` keys in key order, from the primary
        key index and each file's ``kind``, without reading blobs, and stops at the
        ``_VIDEO_REPOOL_CHUNK_ROWS``-th video it re-pools. Only a video with ``#vaudio=`` units
        has its row read past the blob, for ``decode_fallback``. The last chunk queues the
        variant cache. ``after`` and ``params`` are the cursor's condition (see
        :meth:`_file_vector_cursor`). Returns whether any vector changed and whether rows may
        remain: always, as the variant cache's chunks follow.
        """
        keys = self._conn.execute(
            f"""
            SELECT v.path, v.layout_space_id, f.kind
            FROM file_vectors AS v LEFT JOIN files AS f ON f.path = v.path
            WHERE {after}
            ORDER BY v.path, v.layout_space_id LIMIT ?
            """,
            (*params, _VIDEO_REPOOL_SCAN_ROWS),
        ).fetchall()
        changed = False
        repooled = 0
        last: sqlite3.Row | None = None
        for key in keys:
            last = key
            if key["kind"] != "video":
                continue
            path = str(key["path"])
            space_id = str(key["layout_space_id"])
            # Cheapest first.
            if not self._conn.execute(
                """
                SELECT 1 FROM unit_vectors
                WHERE path = ? AND layout_space_id = ?
                  AND SUBSTR(unit_id, LENGTH(?) + 1) LIKE '#vaudio=%'
                """,
                (path, space_id, path),
            ).fetchone():
                continue
            row = self._conn.execute(
                """
                SELECT dim, decode_fallback FROM file_vectors
                WHERE path = ? AND layout_space_id = ?
                """,
                (path, space_id),
            ).fetchone()
            if row["decode_fallback"]:
                continue
            vseg_rows = self._conn.execute(
                """
                SELECT uv.vector_blob
                FROM unit_vectors uv
                LEFT JOIN units u ON u.unit_id = uv.unit_id
                WHERE uv.path = ? AND uv.layout_space_id = ?
                  AND SUBSTR(uv.unit_id, LENGTH(?) + 1) LIKE '#vseg=%'
                  AND uv.vector_blob IS NOT NULL
                ORDER BY COALESCE(u.unit_index, 0), uv.unit_id
                """,
                (path, space_id, path),
            ).fetchall()
            if not vseg_rows:
                continue
            pooled_blob = self._pool_unit_blobs(
                [bytes(r["vector_blob"]) for r in vseg_rows], space_id, int(row["dim"])
            )
            if pooled_blob is not None:
                self._conn.execute(
                    """
                    UPDATE file_vectors
                    SET vector_blob = ?, updated_at = ?
                    WHERE path = ? AND layout_space_id = ?
                    """,
                    (pooled_blob, now, path, space_id),
                )
                changed = True
            repooled += 1
            if repooled == _VIDEO_REPOOL_CHUNK_ROWS:
                break
        more = repooled == _VIDEO_REPOOL_CHUNK_ROWS or len(keys) == _VIDEO_REPOOL_SCAN_ROWS
        self._advance_file_vector_cursor(_VIDEO_REPOOL_KEY, last if more else None)
        if not more:
            self._conn.execute(
                "INSERT OR IGNORE INTO store_meta(key, value) VALUES (?, 'null')",
                (_VIDEO_VARIANT_REPOOL_KEY,),
            )
        return changed, True

    def _repool_video_variants_in_tx(self, now: float) -> tuple[bool, bool]:
        """Re-pool the next chunk of the protocol v2 variant cache's video vectors.

        The cache keeps every variant clients sent to ``embed_paths``, so it has no bound of its
        own. A chunk walks at most ``_VIDEO_VARIANT_REPOOL_SCAN_ROWS`` rows and stops at the
        ``_VIDEO_VARIANT_REPOOL_CHUNK_ROWS``-th with a ``#vaudio=`` unit, whose unit blobs it
        reads. The last chunk queues the eviction of ephemeral video vectors and keeps its
        cursor until that ends: a build from before the eviction's cursor then finds the file
        vectors re-pooled and finishes the rest in one go. Returns whether any vector changed
        and whether rows may remain: always, as the eviction follows.

        Rows go in rowid order, the order variants were first cached, which is mostly the order
        of their units, so a chunk reads unit blobs in runs; key order costs a seek per variant
        (2.5x the in-lock time on a cold cache). The cursor keeps the last row's key (see
        :meth:`_rowid_after`); if that row is gone, the walk starts over, re-pooling some rows
        twice to the same result. A row written behind the cursor is pooled from visual units
        already.
        """
        last_rowid = self._rowid_after(
            _VIDEO_VARIANT_REPOOL_KEY,
            "v2_variant_vectors",
            ("file_sha256", "layout_space_id", "extraction_key"),
        )
        if last_rowid is None:
            return False, False
        keys = self._conn.execute(
            """
            SELECT rowid, file_sha256, layout_space_id, extraction_key FROM v2_variant_vectors
            WHERE rowid > ? ORDER BY rowid LIMIT ?
            """,
            (last_rowid, _VIDEO_VARIANT_REPOOL_SCAN_ROWS),
        ).fetchall()
        changed = False
        repooled = 0
        variant: tuple[str, str, str] | None = None
        for key in keys:
            variant = (
                str(key["file_sha256"]),
                str(key["layout_space_id"]),
                str(key["extraction_key"]),
            )
            # unit_json precedes the unit's blob, so this reads no blob.
            if self._conn.execute(
                """
                SELECT 1 FROM v2_variant_units
                WHERE file_sha256 = ? AND layout_space_id = ? AND extraction_key = ?
                  AND unit_json LIKE '%#vaudio=%'
                """,
                variant,
            ).fetchone():
                changed |= self._repool_video_variant(now, *variant)
                repooled += 1
                if repooled == _VIDEO_VARIANT_REPOOL_CHUNK_ROWS:
                    break
        if variant is not None:
            self._conn.execute(
                "UPDATE store_meta SET value = ? WHERE key = ?",
                (json.dumps(variant), _VIDEO_VARIANT_REPOOL_KEY),
            )
        if not (
            repooled == _VIDEO_VARIANT_REPOOL_CHUNK_ROWS
            or len(keys) == _VIDEO_VARIANT_REPOOL_SCAN_ROWS
        ):
            self._conn.execute(
                "INSERT OR IGNORE INTO store_meta(key, value) VALUES (?, 'null')",
                (_VIDEO_EPHEMERAL_EVICT_KEY,),
            )
        return changed, True

    def _evict_rows_in_tx(
        self,
        meta_key: str,
        table: str,
        key_columns: tuple[str, ...],
        evict_if: str,
        *,
        scan: int,
        limit: int | None = None,
    ) -> tuple[bool, bool]:
        """Delete the rows matching ``evict_if`` among the next ``scan`` rows of ``table`` after a
        rowid cursor (see :meth:`_rowid_after`), stopping at the ``limit``-th deleted.

        Rows go in rowid order. ``evict_if`` and ``key_columns`` must read only columns before
        the row's blob, so the walk reads no blob; deleting a row reads its overflow pages to
        free them. The cursor keeps the key of the last row the walk kept, since a deleted row
        cannot be looked up again; if that row is gone, the walk starts over among the rows
        left. The caller checks that the cursor exists. Returns whether any row was deleted and
        whether rows may remain: once none do, the caller ends the walk and drops the cursor.
        """
        after = self._rowid_after(meta_key, table, key_columns)
        assert after is not None, meta_key
        cap = scan if limit is None else limit
        keys = self._conn.execute(
            f"""
            SELECT rowid, {", ".join(key_columns)}, {evict_if} AS evict
            FROM {table} WHERE rowid > ? ORDER BY rowid LIMIT ?
            """,
            (after, scan),
        ).fetchall()
        evict: list[tuple[int]] = []
        last_kept: sqlite3.Row | None = None
        for key in keys:
            if not key["evict"]:
                last_kept = key
            elif len(evict) < cap:
                evict.append((int(key["rowid"]),))
            else:
                break  # the next walk goes on from the last row kept
        self._conn.executemany(f"DELETE FROM {table} WHERE rowid = ?", evict)
        if len(keys) < scan and len(evict) < cap:
            return bool(evict), False
        # If every row walked went, the next walk still starts after the same kept row.
        if last_kept is not None:
            self._conn.execute(
                "UPDATE store_meta SET value = ? WHERE key = ?",
                (json.dumps([last_kept[column] for column in key_columns]), meta_key),
            )
        return bool(evict), True

    def _evict_ephemeral_videos_in_tx(self) -> tuple[bool, bool]:
        """Evict the video vectors among the next ``_VIDEO_EPHEMERAL_EVICT_ROWS`` ephemeral
        vectors (see :meth:`_evict_rows_in_tx`), and mark the re-pool done after the last.

        Ephemeral video cache rows have no stored unit vectors to re-pool, so they go, and
        on-demand ``embed_paths`` recomputes clean visual vectors. The condition reads only
        ``layout_space_id``, which precedes the blob. Returns whether any row was evicted and
        whether rows may remain.
        """
        evicted, more = self._evict_rows_in_tx(
            _VIDEO_EPHEMERAL_EVICT_KEY,
            "ephemeral_vectors",
            ("file_sha256", "layout_space_id"),
            "layout_space_id LIKE '%|mod=video|ext=%'",
            scan=_VIDEO_EPHEMERAL_EVICT_ROWS,
        )
        if more:
            return evicted, True
        self._conn.execute(
            "DELETE FROM store_meta WHERE key IN (?, ?)",
            (_VIDEO_VARIANT_REPOOL_KEY, _VIDEO_EPHEMERAL_EVICT_KEY),
        )
        self._conn.execute(
            "INSERT OR REPLACE INTO store_meta(key, value) VALUES (?, '1')",
            (_VIDEO_REPOOL_DONE_KEY,),
        )
        return evicted, False

    def _repool_video_variant(self, now: float, sha: str, space_id: str, ext_key: str) -> bool:
        """Re-pool one cached variant's vector from its ``#vseg=`` units if it pooled
        ``#vaudio=`` units too. Returns whether it changed."""
        vrow = self._conn.execute(
            """
            SELECT dim, decode_fallback FROM v2_variant_vectors
            WHERE file_sha256 = ? AND layout_space_id = ? AND extraction_key = ?
            """,
            (sha, space_id, ext_key),
        ).fetchone()
        if vrow["decode_fallback"]:
            return False
        unit_rows = self._conn.execute(
            """
            SELECT unit_json, vector_blob
            FROM v2_variant_units
            WHERE file_sha256 = ? AND layout_space_id = ? AND extraction_key = ?
            ORDER BY unit_index
            """,
            (sha, space_id, ext_key),
        ).fetchall()
        vseg_blobs: list[bytes] = []
        has_vaudio = False
        for urow in unit_rows:
            meta = json.loads(str(urow["unit_json"]))
            if str(meta.get("kind", "")) != "video":
                continue
            suffix = str(meta.get("unit_suffix", ""))
            if suffix.startswith("#vseg=") and urow["vector_blob"] is not None:
                vseg_blobs.append(bytes(urow["vector_blob"]))
            elif suffix.startswith("#vaudio="):
                has_vaudio = True
        if not (has_vaudio and vseg_blobs):
            return False
        pooled_blob = self._pool_unit_blobs(vseg_blobs, space_id, int(vrow["dim"]))
        if pooled_blob is None:
            return False
        self._conn.execute(
            """
            UPDATE v2_variant_vectors
            SET vector_blob = ?, updated_at = ?
            WHERE file_sha256 = ? AND layout_space_id = ? AND extraction_key = ?
            """,
            (pooled_blob, now, sha, space_id, ext_key),
        )
        return True

    def _migrate_retry_image_decode_failures(self) -> None:
        """Forget, once, image failures that the ``media_index.imaging`` decode policy can fix.

        An unchanged file that failed is not retried, so images refused under Pillow's defaults
        (cut-off or corrupted data, or JPEGs over about 179 MP) would otherwise stay unindexed.
        Files that still fail are recorded again on their next run.
        """
        done = self._conn.execute(
            "SELECT 1 FROM store_meta WHERE key = 'image_decode_policy_v1'"
        ).fetchone()
        if done is not None:
            return
        self._conn.execute(
            """
            DELETE FROM file_failures
            WHERE error LIKE 'image file is truncated%'
               OR error LIKE '% when reading image file'
               OR error LIKE '%could be decompression bomb DOS attack.'
            """
        )
        self._conn.execute(
            "INSERT INTO store_meta(key, value) VALUES ('image_decode_policy_v1', '1')"
        )

    def _migrate_alpha_unchecked(self) -> None:
        """Create the transparency-check marks and queue the marking of legacy images, once the
        image caches are evicted.

        The marks live in ``alpha_unchecked_vectors``, one row per marked file vector, which
        goes with its vector row. Marking a ``file_vectors`` column instead rewrote every image
        row's vector blob inside init's write lock (#72). The table is created here, never
        ahead of this check, and marking images reads every file vector's key, so init only
        records it: :meth:`_mark_alpha_unchecked_chunk` marks them after init commits. Builds
        that marked in init see the table, skip the marking, and read the marks made so far
        until a new build finishes it on its next open. Indexes that marked rows in the old
        ``alpha_unchecked`` column carry those marks over, read through its partial index, and
        keep the column unread: dropping it would rewrite the table.

        Content-addressed caches carry no source path to probe, so their image entries go and
        the next ad-hoc or v2 request recomputes them with composited transparency. Neither
        cache has a bound, so when either has a row, init only queues the eviction (see
        :meth:`_evict_image_caches_chunk`), whose last chunk creates the table and queues the
        marking. Older builds evict in init whenever the table is missing, so one opened before
        the eviction ends evicts the rest in one go rather than reading stale image vectors.
        They also queue the marking with a plain INSERT, which fails if the key is there, so this
        build queues it only in the transaction that creates the table.
        """
        if self._drop_alpha_evict_cursors_if_done():
            return
        cols = {
            str(row["name"])
            for row in self._conn.execute("PRAGMA table_info(file_vectors)").fetchall()
        }
        if "alpha_unchecked" in cols:
            # The column's migration already evicted the image caches.
            self._create_alpha_unchecked_table()
            self._conn.execute(
                """
                INSERT INTO alpha_unchecked_vectors (path, layout_space_id)
                SELECT path, layout_space_id FROM file_vectors WHERE alpha_unchecked = 1
                """
            )
            self._conn.execute("DROP INDEX IF EXISTS idx_vectors_alpha_unchecked")
            return
        if self._alpha_evict_pending():
            return  # resumed after init
        if any(
            self._conn.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone()
            for table in ("ephemeral_vectors", "v2_variant_vectors")
        ):
            self._conn.executemany(
                "INSERT INTO store_meta(key, value) VALUES (?, 'null')",
                [(key,) for key in _ALPHA_EVICT_CURSOR_KEYS],
            )
            return
        self._queue_alpha_marking_in_tx()

    def _alpha_evict_pending(self) -> bool:
        """Whether either image cache's eviction cursor is in ``store_meta``."""
        placeholders = ", ".join("?" * len(_ALPHA_EVICT_CURSOR_KEYS))
        return bool(
            self._conn.execute(
                f"SELECT 1 FROM store_meta WHERE key IN ({placeholders})", _ALPHA_EVICT_CURSOR_KEYS
            ).fetchone()
        )

    def _drop_alpha_evict_cursors_if_done(self) -> bool:
        """Drop the image caches' eviction cursors if ``alpha_unchecked_vectors`` exists, and
        return whether it does: an older build, opened meanwhile, may have evicted the rest."""
        if not self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'alpha_unchecked_vectors'"
        ).fetchone():
            return False
        placeholders = ", ".join("?" * len(_ALPHA_EVICT_CURSOR_KEYS))
        self._conn.execute(
            f"DELETE FROM store_meta WHERE key IN ({placeholders})", _ALPHA_EVICT_CURSOR_KEYS
        )
        return True

    def _create_alpha_unchecked_table(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE alpha_unchecked_vectors (
                path TEXT NOT NULL,
                layout_space_id TEXT NOT NULL,
                PRIMARY KEY (path, layout_space_id),
                FOREIGN KEY (path, layout_space_id)
                    REFERENCES file_vectors(path, layout_space_id) ON DELETE CASCADE
            ) WITHOUT ROWID
            """
        )

    def _queue_alpha_marking_in_tx(self) -> None:
        """Create ``alpha_unchecked_vectors`` and queue the marking of legacy images."""
        self._create_alpha_unchecked_table()
        if self._conn.execute("SELECT 1 FROM file_vectors LIMIT 1").fetchone():
            self._conn.execute(
                "INSERT INTO store_meta(key, value) VALUES (?, 'null')", (_ALPHA_MARK_KEY,)
            )

    def _evict_image_caches_chunk(self) -> bool:
        """Evict the image entries among the next ephemeral vectors or, once those are walked,
        the next cached variants, each under a cursor of its own (see :meth:`_evict_rows_in_tx`).

        A chunk walks at most ``_ALPHA_EVICT_SCAN_ROWS`` rows and deletes at most
        ``_ALPHA_VARIANT_EVICT_ROWS`` variants, each with its units. The last one creates
        ``alpha_unchecked_vectors`` and queues the marking (see :meth:`_migrate_alpha_unchecked`).
        Returns whether rows may remain.
        """
        with self._write_transaction():
            if self._drop_alpha_evict_cursors_if_done():
                return False  # an older build, opened meanwhile, finished the rest in one go
            if self._conn.execute(
                "SELECT 1 FROM store_meta WHERE key = ?", (_ALPHA_EPHEMERAL_EVICT_KEY,)
            ).fetchone():
                key = _ALPHA_EPHEMERAL_EVICT_KEY
                _, more = self._evict_rows_in_tx(
                    key,
                    "ephemeral_vectors",
                    ("file_sha256", "layout_space_id"),
                    "layout_space_id NOT LIKE '%|mod=%' "
                    "OR layout_space_id LIKE '%|mod=image|ext=%'",
                    scan=_ALPHA_EVICT_SCAN_ROWS,
                )
            else:
                key = _ALPHA_VARIANT_EVICT_KEY
                _, more = self._evict_rows_in_tx(
                    key,
                    "v2_variant_vectors",
                    ("file_sha256", "layout_space_id", "extraction_key"),
                    "extraction_key LIKE 'image:%'",
                    scan=_ALPHA_EVICT_SCAN_ROWS,
                    limit=_ALPHA_VARIANT_EVICT_ROWS,
                )
            if more:
                return True
            self._conn.execute("DELETE FROM store_meta WHERE key = ?", (key,))
            if self._alpha_evict_pending():
                return True
            self._queue_alpha_marking_in_tx()
            return False

    def _mark_alpha_unchecked_chunk(self) -> bool:
        """Mark the images among the next ``_ALPHA_MARK_CHUNK_ROWS`` file vectors.

        Returns whether rows may remain. Keys come from the primary key index, without reading
        blobs, and the cursor runs over every key, so a chunk reads a bounded number of rows
        however few of them are images.
        """
        with self._write_transaction():
            cursor = self._file_vector_cursor(_ALPHA_MARK_KEY)
            if cursor is None:
                return False
            after, params = cursor
            keys = self._conn.execute(
                f"""
                SELECT v.path, v.layout_space_id, f.kind
                FROM file_vectors AS v LEFT JOIN files AS f ON f.path = v.path
                WHERE {after}
                ORDER BY v.path, v.layout_space_id LIMIT ?
                """,
                (*params, _ALPHA_MARK_CHUNK_ROWS),
            ).fetchall()
            self._conn.executemany(
                "INSERT INTO alpha_unchecked_vectors (path, layout_space_id) VALUES (?, ?)",
                [(key["path"], key["layout_space_id"]) for key in keys if key["kind"] == "image"],
            )
            more = len(keys) == _ALPHA_MARK_CHUNK_ROWS
            self._advance_file_vector_cursor(_ALPHA_MARK_KEY, keys[-1] if more else None)
            return more

    def _migrate_files_casefold_columns(self) -> None:
        """Add and backfill Unicode casefolded filename/stem columns on legacy databases."""
        cols = {
            str(row["name"]) for row in self._conn.execute("PRAGMA table_info(files)").fetchall()
        }
        added = False
        if "filename_cf" not in cols:
            self._conn.execute("ALTER TABLE files ADD COLUMN filename_cf TEXT NOT NULL DEFAULT ''")
            added = True
        if "stem_cf" not in cols:
            self._conn.execute("ALTER TABLE files ADD COLUMN stem_cf TEXT NOT NULL DEFAULT ''")
            added = True

        if added:
            rows = self._conn.execute("SELECT path FROM files").fetchall()
        else:
            rows = self._conn.execute(
                "SELECT path FROM files WHERE filename_cf = '' OR stem_cf = ''"
            ).fetchall()

        if rows:
            updates = [
                (
                    Path(str(row["path"])).name.casefold(),
                    Path(str(row["path"])).stem.casefold(),
                    str(row["path"]),
                )
                for row in rows
            ]
            self._conn.executemany(
                "UPDATE files SET filename_cf = ?, stem_cf = ? WHERE path = ?",
                updates,
            )

    def upsert_folder(
        self,
        root_path: str,
        excludes: Sequence[str] = (),
        *,
        include_code: bool | None = None,
        deepseek_ocr: bool | None = None,
    ) -> None:
        """Register or update an indexed folder root and its optional indexing flags."""
        self._refuse_open_transaction()
        existing = self.get_folder_config(root_path)
        eff_code = (
            include_code
            if include_code is not None
            else (existing.include_code if existing is not None else False)
        )
        eff_ds = (
            deepseek_ocr
            if deepseek_ocr is not None
            else (existing.deepseek_ocr if existing is not None else False)
        )
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO folders (
                    root_path, excludes_json, include_code, deepseek_ocr, added_at
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(root_path) DO UPDATE SET
                    excludes_json = excluded.excludes_json,
                    include_code = excluded.include_code,
                    deepseek_ocr = excluded.deepseek_ocr
                """,
                (root_path, json.dumps(list(excludes)), int(eff_code), int(eff_ds), time.time()),
            )

    def get_folder_config(self, root_path: str) -> FolderConfig | None:
        """Return the stored folder configuration for ``root_path``, if registered."""
        row = self._conn.execute(
            """
            SELECT root_path, excludes_json, include_code, deepseek_ocr
            FROM folders
            WHERE root_path = ?
            """,
            (root_path,),
        ).fetchone()
        if row is None:
            return None
        return FolderConfig(
            root_path=str(row["root_path"]),
            excludes=tuple(json.loads(row["excludes_json"])),
            include_code=bool(row["include_code"]),
            deepseek_ocr=bool(row["deepseek_ocr"]),
        )

    def remove_folder(self, root_path: str) -> dict[str, int]:
        """Remove a folder registration and purge all files, units, vectors, and FTS rows."""
        self._refuse_open_transaction()
        norm = str(Path(root_path).expanduser().resolve())
        rows = self._conn.execute("SELECT path FROM files WHERE root_path = ?", (norm,)).fetchall()
        paths = [str(row["path"]) for row in rows]
        with self._conn:
            for path in paths:
                self._conn.execute("DELETE FROM fts_units WHERE path = ?", (path,))
                self._conn.execute("DELETE FROM fts_files WHERE path = ?", (path,))
                self._conn.execute("DELETE FROM files WHERE path = ?", (path,))
            self._conn.execute("DELETE FROM file_failures WHERE root_path = ?", (norm,))
            cur = self._conn.execute("DELETE FROM folders WHERE root_path = ?", (norm,))
            removed_folders = int(cur.rowcount)
            if paths:
                self._bump_vector_generation_in_tx()
        return {"removed_folders": removed_folders, "removed_files": len(paths)}

    def list_folders(self) -> list[tuple[str, list[str]]]:
        """Return all registered folder roots and their excluded subpaths."""
        rows = self._conn.execute(
            "SELECT root_path, excludes_json FROM folders ORDER BY root_path"
        ).fetchall()
        return [(str(row["root_path"]), list(json.loads(row["excludes_json"]))) for row in rows]

    def list_folder_configs(self) -> list[FolderConfig]:
        """Return full folder configurations including opt-in flags."""
        rows = self._conn.execute(
            """
            SELECT root_path, excludes_json, include_code, deepseek_ocr
            FROM folders
            ORDER BY root_path
            """
        ).fetchall()
        return [
            FolderConfig(
                root_path=str(row["root_path"]),
                excludes=tuple(json.loads(row["excludes_json"])),
                include_code=bool(row["include_code"]),
                deepseek_ocr=bool(row["deepseek_ocr"]),
            )
            for row in rows
        ]

    def get_file_meta(self, path: str, layout_space_id: str) -> IndexedFileMeta | None:
        """Fetch per-layout incremental-indexing metadata for a path."""
        row = self._conn.execute(
            """
            SELECT path, source_size, source_mtime_ns, source_sha256, layout_space_id,
                pipeline_sig
            FROM file_vectors
            WHERE path = ? AND layout_space_id = ?
            """,
            (path, layout_space_id),
        ).fetchone()
        if row is None:
            return None
        return IndexedFileMeta(
            path=str(row["path"]),
            size=int(row["source_size"]),
            mtime_ns=int(row["source_mtime_ns"]),
            file_sha256=str(row["source_sha256"]),
            layout_space_id=str(row["layout_space_id"]),
            pipeline_sig=str(row["pipeline_sig"]),
        )

    def get_file_failure(self, path: str, layout_space_id: str) -> FailedFileMeta | None:
        """Fetch a recorded indexing failure for a path and layout space."""
        row = self._conn.execute(
            """
            SELECT path, root_path, source_size, source_mtime_ns, layout_space_id, error,
                pipeline_sig
            FROM file_failures
            WHERE path = ? AND layout_space_id = ?
            """,
            (path, layout_space_id),
        ).fetchone()
        if row is None:
            return None
        return FailedFileMeta(
            path=str(row["path"]),
            root_path=str(row["root_path"]),
            size=int(row["source_size"]),
            mtime_ns=int(row["source_mtime_ns"]),
            layout_space_id=str(row["layout_space_id"]),
            error=str(row["error"]),
            pipeline_sig=str(row["pipeline_sig"]),
        )

    def get_known_file_stamps(
        self, layout_space_id: str
    ) -> tuple[dict[str, tuple[int, int, str]], dict[str, tuple[int, int, str]]]:
        """Bulk-load ``(size, mtime_ns, pipeline_sig)`` maps for indexed and failed files."""
        indexed: dict[str, tuple[int, int, str]] = {}
        for row in self._conn.execute(
            """
            SELECT path, source_size, source_mtime_ns, pipeline_sig
            FROM file_vectors
            WHERE layout_space_id = ?
            """,
            (layout_space_id,),
        ).fetchall():
            indexed[str(row["path"])] = (
                int(row["source_size"]),
                int(row["source_mtime_ns"]),
                str(row["pipeline_sig"]),
            )
        failed: dict[str, tuple[int, int, str]] = {}
        for row in self._conn.execute(
            """
            SELECT path, source_size, source_mtime_ns, pipeline_sig
            FROM file_failures
            WHERE layout_space_id = ?
            """,
            (layout_space_id,),
        ).fetchall():
            failed[str(row["path"])] = (
                int(row["source_size"]),
                int(row["source_mtime_ns"]),
                str(row["pipeline_sig"]),
            )
        return indexed, failed

    def get_alpha_unchecked_paths(self, layout_space_id: str) -> set[str]:
        """Return indexed paths in ``layout_space_id`` still awaiting a transparency check."""
        return {
            str(row["path"])
            for row in self._conn.execute(
                "SELECT path FROM alpha_unchecked_vectors WHERE layout_space_id = ?",
                (layout_space_id,),
            ).fetchall()
        }

    def clear_alpha_unchecked(
        self,
        layout_space_id: str,
        rows: Sequence[tuple[str, int, int]],
    ) -> int:
        """Drop the transparency-check marks of verified-opaque ``(path, size, mtime_ns)`` rows.

        Leaves the vector rows, their ``updated_at`` and ``vector_generation`` untouched so
        incremental clients and cached manifold layouts do not refetch unchanged opaque vectors.
        """
        self._refuse_open_transaction()
        if not rows:
            return 0
        with self._write_transaction():
            cur = self._conn.executemany(
                """
                DELETE FROM alpha_unchecked_vectors
                WHERE path = :path
                  AND layout_space_id = :space
                  AND EXISTS (
                      SELECT 1 FROM file_vectors
                      WHERE path = :path
                        AND layout_space_id = :space
                        AND source_size = :size
                        AND source_mtime_ns = :mtime_ns
                  )
                """,
                [
                    {
                        "path": path,
                        "space": layout_space_id,
                        "size": int(size),
                        "mtime_ns": int(mtime_ns),
                    }
                    for path, size, mtime_ns in rows
                ],
            )
            return int(cur.rowcount) if cur.rowcount and cur.rowcount > 0 else 0

    def record_file_failure(
        self,
        *,
        path: str,
        root_path: str,
        size: int,
        mtime_ns: int,
        layout_space_id: str,
        error: str,
        pipeline_sig: str = "",
    ) -> None:
        """Persist a per-snapshot indexing failure so incremental batches advance past it."""
        with self._write_transaction() as now:
            self._conn.execute(
                """
                INSERT INTO file_failures (
                    path, root_path, layout_space_id, source_size, source_mtime_ns,
                    error, failed_at, pipeline_sig
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(path, layout_space_id) DO UPDATE SET
                    root_path = excluded.root_path,
                    source_size = excluded.source_size,
                    source_mtime_ns = excluded.source_mtime_ns,
                    error = excluded.error,
                    failed_at = excluded.failed_at,
                    pipeline_sig = excluded.pipeline_sig
                """,
                (
                    path,
                    root_path,
                    layout_space_id,
                    size,
                    mtime_ns,
                    error,
                    now,
                    pipeline_sig,
                ),
            )

    def list_file_failures(self, layout_space_id: str | None = None) -> dict[str, str]:
        """Return failed file paths mapped to their error message."""
        if layout_space_id is not None:
            rows = self._conn.execute(
                """
                SELECT path, error FROM file_failures
                WHERE layout_space_id = ?
                ORDER BY path
                """,
                (layout_space_id,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT path, error FROM file_failures ORDER BY path"
            ).fetchall()
        return {str(row["path"]): str(row["error"]) for row in rows}

    def count_failed_files(self, layout_space_id: str | None = None) -> int:
        """Count distinct paths currently recorded in ``file_failures``."""
        if layout_space_id is not None:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM file_failures WHERE layout_space_id = ?",
                (layout_space_id,),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT COUNT(DISTINCT path) AS n FROM file_failures"
            ).fetchone()
        return int(row["n"]) if row is not None else 0

    def resolve_root_for_path(self, path: Path) -> str:
        """Return the matching registered root for ``path``, else existing root, else parent."""
        resolved = path.expanduser().resolve()
        existing = self._conn.execute(
            "SELECT root_path FROM files WHERE path = ?", (str(resolved),)
        ).fetchone()
        folders = self.list_folders()
        # Pick the deepest registered folder containing `resolved`.
        matches = [
            root
            for root, _ in folders
            if resolved == Path(root) or resolved.is_relative_to(Path(root))
        ]
        if matches:
            return max(matches, key=len)
        if existing is not None:
            return str(existing["root_path"])
        return str(resolved.parent)

    def _write_indexed_file_in_tx(self, rec: IndexedFileWrite) -> bool:
        """Validate and upsert one indexed file inside an already-active write transaction."""
        now = self._monotonic_write_time()
        if rec.validate_before_write is not None and not rec.validate_before_write():
            return False
        vec_f32 = np.asarray(rec.vector, dtype=np.float32)
        blob = vec_f32.tobytes()
        p = Path(rec.path)
        filename_cf = p.name.casefold()
        stem_cf = p.stem.casefold()
        prev = self._conn.execute(
            "SELECT size, mtime_ns, file_sha256 FROM files WHERE path = ?",
            (rec.path,),
        ).fetchone()
        file_changed = prev is not None and (
            int(prev["size"]) != rec.size
            or int(prev["mtime_ns"]) != rec.mtime_ns
            or str(prev["file_sha256"]) != rec.digest
        )
        if file_changed:
            self._conn.execute(
                "DELETE FROM file_vectors WHERE path = ? AND layout_space_id != ?",
                (rec.path, rec.layout_space_id),
            )
            self._conn.execute("DELETE FROM units WHERE path = ?", (rec.path,))

        self._conn.execute(
            """
            INSERT INTO files (
                path, root_path, filename_cf, stem_cf, size, mtime_ns,
                file_sha256, kind, width, height, indexed_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(path) DO UPDATE SET
                root_path = excluded.root_path,
                filename_cf = excluded.filename_cf,
                stem_cf = excluded.stem_cf,
                size = excluded.size,
                mtime_ns = excluded.mtime_ns,
                file_sha256 = excluded.file_sha256,
                kind = excluded.kind,
                width = excluded.width,
                height = excluded.height,
                indexed_at = excluded.indexed_at
            """,
            (
                rec.path,
                rec.root_path,
                filename_cf,
                stem_cf,
                rec.size,
                rec.mtime_ns,
                rec.digest,
                rec.kind,
                rec.width,
                rec.height,
                now,
            ),
        )
        # Keep the transparency-check mark when updating ``file_vectors`` without rewriting
        # existing ``unit_vectors`` (e.g. ``embed_images(persist=True)`` on an unchanged
        # image with stored single-/multi-vector units), so ``index_folders`` still refreshes
        # the stale unit rows.
        clear_alpha = (
            file_changed
            or bool(rec.units)
            or self._conn.execute(
                "SELECT 1 FROM unit_vectors WHERE path = ? AND layout_space_id = ? LIMIT 1",
                (rec.path, rec.layout_space_id),
            ).fetchone()
            is None
        )
        self._conn.execute(
            """
            INSERT INTO file_vectors (
                path, layout_space_id, source_size, source_mtime_ns,
                source_sha256, dim, vector_blob, updated_at, pipeline_sig,
                extraction_key, decode_fallback, unit_count, model_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(path, layout_space_id) DO UPDATE SET
                source_size = excluded.source_size,
                source_mtime_ns = excluded.source_mtime_ns,
                source_sha256 = excluded.source_sha256,
                dim = excluded.dim,
                vector_blob = excluded.vector_blob,
                updated_at = excluded.updated_at,
                pipeline_sig = excluded.pipeline_sig,
                extraction_key = excluded.extraction_key,
                decode_fallback = excluded.decode_fallback,
                unit_count = excluded.unit_count,
                model_id = excluded.model_id
            """,
            (
                rec.path,
                rec.layout_space_id,
                rec.size,
                rec.mtime_ns,
                rec.digest,
                int(vec_f32.shape[0]),
                blob,
                now,
                rec.pipeline_sig,
                rec.extraction_key,
                int(rec.decode_fallback),
                max(1, len(rec.units)),
                rec.model_id or None,
            ),
        )
        if clear_alpha:
            self._conn.execute(
                "DELETE FROM alpha_unchecked_vectors WHERE path = ? AND layout_space_id = ?",
                (rec.path, rec.layout_space_id),
            )
        if rec.pipeline_sig:
            # Units and FTS rows are shared by path across layouts, so another
            # layout's vectors for an older audio pipeline no longer match them. Drop
            # them: that layout re-indexes the file and serves nothing stale meanwhile.
            stale = [
                str(row["layout_space_id"])
                for row in self._conn.execute(
                    """
                    SELECT layout_space_id FROM file_vectors
                    WHERE path = ? AND layout_space_id != ? AND pipeline_sig != ?
                    """,
                    (rec.path, rec.layout_space_id, rec.pipeline_sig),
                ).fetchall()
            ]
            for other in stale:
                self._conn.execute(
                    "DELETE FROM unit_vectors WHERE path = ? AND layout_space_id = ?",
                    (rec.path, other),
                )
                self._conn.execute(
                    "DELETE FROM file_vectors WHERE path = ? AND layout_space_id = ?",
                    (rec.path, other),
                )
            if stale:
                self._bump_vector_generation_in_tx()
        self._conn.execute("DELETE FROM fts_files WHERE path = ?", (rec.path,))
        self._conn.execute(
            "INSERT INTO fts_files (path, filename, stem) VALUES (?, ?, ?)",
            (rec.path, p.name, p.stem),
        )
        if rec.units:
            self._conn.execute("DELETE FROM fts_units WHERE path = ?", (rec.path,))
            self._conn.execute(
                "DELETE FROM unit_vectors WHERE path = ? AND layout_space_id = ?",
                (rec.path, rec.layout_space_id),
            )
            new_unit_ids = {u.unit_id for u in rec.units}
            existing_unit_rows = self._conn.execute(
                "SELECT unit_id FROM units WHERE path = ?", (rec.path,)
            ).fetchall()
            for row in existing_unit_rows:
                old_uid = str(row["unit_id"])
                if old_uid not in new_unit_ids:
                    self._conn.execute("DELETE FROM units WHERE unit_id = ?", (old_uid,))

            for unit in rec.units:
                box_json = json.dumps(list(unit.box)) if unit.box is not None else None
                self._conn.execute(
                    """
                    INSERT INTO units (
                        unit_id, path, root_path, kind, unit_index,
                        page, box_json, start_sec, end_sec, char_start, char_end,
                        text, transcript, features_json, caption,
                        source_size, source_mtime_ns, source_sha256, extraction_key,
                        updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(unit_id) DO UPDATE SET
                        root_path = excluded.root_path,
                        kind = excluded.kind,
                        unit_index = excluded.unit_index,
                        page = excluded.page,
                        box_json = excluded.box_json,
                        start_sec = excluded.start_sec,
                        end_sec = excluded.end_sec,
                        char_start = excluded.char_start,
                        char_end = excluded.char_end,
                        text = excluded.text,
                        transcript = excluded.transcript,
                        features_json = excluded.features_json,
                        caption = excluded.caption,
                        source_size = excluded.source_size,
                        source_mtime_ns = excluded.source_mtime_ns,
                        source_sha256 = excluded.source_sha256,
                        extraction_key = excluded.extraction_key,
                        updated_at = excluded.updated_at
                    """,
                    (
                        unit.unit_id,
                        rec.path,
                        rec.root_path,
                        unit.kind,
                        unit.unit_index,
                        unit.page,
                        box_json,
                        unit.start_sec,
                        unit.end_sec,
                        unit.char_start,
                        unit.char_end,
                        unit.text,
                        unit.transcript,
                        unit.features_json,
                        unit.caption,
                        rec.size,
                        rec.mtime_ns,
                        rec.digest,
                        rec.extraction_key,
                        now,
                    ),
                )
                u_vec_blob: bytes | None = None
                u_mv_blob: bytes | None = None
                u_dim = int(vec_f32.shape[0])
                u_repr = rec.representation
                if unit.multi_vector is not None:
                    u_mv_blob = unit.multi_vector.to_bytes()
                    u_dim = unit.multi_vector.dim
                    u_repr = "multi_vector_int8"
                if unit.vector is not None:
                    u_f32 = np.asarray(unit.vector, dtype=np.float32)
                    u_vec_blob = u_f32.tobytes()
                    if u_mv_blob is None:
                        u_dim = int(u_f32.shape[0])
                elif u_mv_blob is None:
                    u_vec_blob = blob

                self._conn.execute(
                    """
                    INSERT INTO unit_vectors (
                        unit_id, path, layout_space_id, model_id, representation,
                        dim, vector_blob, multi_vector_blob, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(unit_id, layout_space_id) DO UPDATE SET
                        model_id = excluded.model_id,
                        representation = excluded.representation,
                        dim = excluded.dim,
                        vector_blob = excluded.vector_blob,
                        multi_vector_blob = excluded.multi_vector_blob,
                        updated_at = excluded.updated_at
                    """,
                    (
                        unit.unit_id,
                        rec.path,
                        rec.layout_space_id,
                        rec.model_id,
                        u_repr,
                        u_dim,
                        u_vec_blob,
                        u_mv_blob,
                        now,
                    ),
                )
                self._conn.execute(
                    """
                    INSERT INTO fts_units (
                        unit_id, path, filename, text, transcript, caption
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        unit.unit_id,
                        rec.path,
                        p.name,
                        unit.text,
                        unit.transcript,
                        unit.caption,
                    ),
                )
        self._conn.execute(
            "DELETE FROM file_failures WHERE path = ? AND layout_space_id = ?",
            (rec.path, rec.layout_space_id),
        )
        return True

    def upsert_indexed_files_batch(self, records: Sequence[IndexedFileWrite]) -> list[bool]:
        """Validate and persist a batch of indexed files inside one SQLite write transaction."""
        self._refuse_open_transaction()
        if not records:
            return []
        prev_isolation = self._conn.isolation_level
        self._conn.isolation_level = None
        results: list[bool] = []
        try:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                for rec in records:
                    results.append(self._write_indexed_file_in_tx(rec))
                if any(results):
                    self._conn.execute("COMMIT")
                else:
                    self._conn.execute("ROLLBACK")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        finally:
            self._conn.isolation_level = prev_isolation
        return results

    def upsert_indexed_file(
        self,
        *,
        path: str,
        root_path: str,
        size: int,
        mtime_ns: int,
        digest: str,
        kind: str,
        width: int | None,
        height: int | None,
        layout_space_id: str,
        vector: np.ndarray,
        units: Sequence[UnitRecord] = (),
        model_id: str = "",
        representation: str = "single_vector",
        validate_before_write: Callable[[], bool] | None = None,
        pipeline_sig: str = "",
        extraction_key: str = "",
        decode_fallback: bool = False,
    ) -> bool:
        """Atomically validate and persist one file record, its layout vector, units, and FTS5.

        Acquires SQLite's ``BEGIN IMMEDIATE`` write lock before invoking
        ``validate_before_write`` so concurrent connections cannot interleave a
        snapshot check with a newer replacement write. Its rows are stamped once it holds the
        lock (see :meth:`write_cutoff`).
        """
        return self.upsert_indexed_files_batch(
            [
                IndexedFileWrite(
                    path=path,
                    root_path=root_path,
                    size=size,
                    mtime_ns=mtime_ns,
                    digest=digest,
                    kind=kind,
                    width=width,
                    height=height,
                    layout_space_id=layout_space_id,
                    vector=vector,
                    units=units,
                    model_id=model_id,
                    representation=representation,
                    validate_before_write=validate_before_write,
                    pipeline_sig=pipeline_sig,
                    extraction_key=extraction_key,
                    decode_fallback=decode_fallback,
                )
            ]
        )[0]

    def write_cutoff(self) -> float:
        """``time.time()`` read while holding SQLite's write lock, which is let go at once.

        Each ``indexed_at`` and ``failed_at`` is read the same way, inside its writer's
        transaction. One connection holds the lock at a time, so a row committed after this
        returns is stamped no earlier, on a clock that does not step back, and one stamped
        earlier was committed before this took the lock."""
        with self._write_transaction() as now:
            return now

    def paths_page(
        self, table: Literal["files", "file_failures"], root_path: str, after_rowid: int, limit: int
    ) -> list[tuple[int, str]]:
        """Up to ``limit`` rows of ``table`` under ``root_path`` past ``after_rowid``, in rowid
        order: ``(rowid, path)``."""
        rows = self._conn.execute(
            f"SELECT rowid, path FROM {table} WHERE root_path = ? AND rowid > ? ORDER BY rowid "
            "LIMIT ?",
            (root_path, after_rowid, limit),
        ).fetchall()
        return [(int(row["rowid"]), str(row["path"])) for row in rows]

    def prune_older(
        self,
        table: Literal["files", "file_failures"],
        root_path: str,
        paths: Iterable[str],
        before: float,
    ) -> int:
        """Forget the rows of ``table`` for ``paths`` under ``root_path`` last written before
        ``before`` (``indexed_at``/``failed_at``). Returns the rows forgotten."""
        self._refuse_open_transaction()
        written_at = "indexed_at" if table == "files" else "failed_at"
        pruned = 0
        with self._conn:
            for path in paths:
                cur = self._conn.execute(
                    f"DELETE FROM {table} WHERE root_path = ? AND path = ? AND {written_at} < ?",
                    (root_path, path, before),
                )
                if cur.rowcount and table == "files":
                    self._conn.execute("DELETE FROM fts_units WHERE path = ?", (path,))
                    self._conn.execute("DELETE FROM fts_files WHERE path = ?", (path,))
                pruned += cur.rowcount
            if pruned > 0 and table == "files":
                self._bump_vector_generation_in_tx()
        return pruned

    def count_indexed_files(self) -> int:
        """Count permanently indexed files."""
        row = self._conn.execute("SELECT COUNT(*) AS n FROM files").fetchone()
        return int(row["n"]) if row is not None else 0

    def count_indexed_units(self) -> int:
        """Count permanently indexed multimodal units."""
        row = self._conn.execute("SELECT COUNT(*) AS n FROM units").fetchone()
        return int(row["n"]) if row is not None else 0

    def counts_by_kind(self) -> dict[str, int]:
        """Count indexed files grouped by file kind."""
        rows = self._conn.execute(
            "SELECT kind, COUNT(*) AS n FROM files GROUP BY kind ORDER BY kind"
        ).fetchall()
        return {str(row["kind"]): int(row["n"]) for row in rows}

    def list_layout_spaces(self, roots: Sequence[str] | None = None) -> list[tuple[str, int, int]]:
        """Return (space, dimension, file count) for indexed layouts."""
        where, params = _build_root_filter_sql(roots) if roots else ("1", [])
        rows = self._conn.execute(
            f"""
            SELECT v.layout_space_id, v.dim, COUNT(*)
            FROM file_vectors v JOIN files f ON f.path=v.path
            WHERE {where} GROUP BY v.layout_space_id,v.dim ORDER BY v.layout_space_id,v.dim
        """,
            params,
        )
        return [(str(r[0]), int(r[1]), int(r[2])) for r in rows]

    def layout_space_model_id(self, layout_space_id: str) -> str | None:
        """Return the model id stored with a space's file vectors, or None without one.

        A space is keyed by its model, so its rows name one model; rows that record none are
        left out. None when no row names one, or when they disagree. Each bound is one seek in
        the space's model index.
        """
        row = self._conn.execute(
            "SELECT (SELECT MIN(model_id) FROM file_vectors WHERE layout_space_id=:s), "
            "(SELECT MAX(model_id) FROM file_vectors WHERE layout_space_id=:s)",
            {"s": layout_space_id},
        ).fetchone()
        return str(row[0]) if row[0] is not None and row[0] == row[1] else None

    def get_vectors_for_space(
        self,
        layout_space_id: str,
        *,
        paths: Sequence[str] | None = None,
        roots: Sequence[str] | None = None,
    ) -> dict[str, np.ndarray]:
        return {
            r.path: r.vector
            for r in self.load_vectors(layout_space_id=layout_space_id, paths=paths, roots=roots)
        }

    def get_layout(self, key: str, digest: str) -> tuple[np.ndarray, float, float, str] | None:
        row = self._conn.execute(
            """
            SELECT coords_blob, path_count, scale_p98, fit_seconds, params_json, method
            FROM manifold_layouts
            WHERE cache_key=? AND catalog_digest=?
        """,
            (key, digest),
        ).fetchone()
        if row is None:
            return None
        count = int(row[1])
        raw = np.frombuffer(row[0], dtype="<f4")
        dims = 2 if str(row[5]).endswith("_2d") else 3
        if count == 0:
            coords = raw.reshape(0, dims)
        else:
            if raw.size != count * dims:
                return None
            coords = raw.reshape(count, dims)
        return coords, float(row[2]), float(row[3]), str(json.loads(row[4])["device_used"])

    def put_layout(
        self,
        key: str,
        *,
        method: str,
        weights_json: str,
        params_json: str,
        digest: str,
        paths: Sequence[str],
        coords: np.ndarray,
        scale: float,
        seconds: float,
        generation: int,
    ) -> None:
        with self._write_transaction() as now:
            if generation != self.vector_generation():
                return
            self._conn.execute(
                """
                INSERT OR REPLACE INTO manifold_layouts
                (cache_key,method,space_weights_json,params_json,catalog_digest,path_count,
                 paths_json,coords_blob,scale_p98,fit_seconds,updated_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """,
                (
                    key,
                    method,
                    weights_json,
                    params_json,
                    digest,
                    len(paths),
                    json.dumps(paths),
                    coords.astype("<f4", copy=False).tobytes(),
                    scale,
                    seconds,
                    now,
                ),
            )

    @staticmethod
    def _layout_filters(
        layout_space_id: str | Sequence[str],
        paths: Sequence[str] | None,
        roots: Sequence[str] | None,
    ) -> tuple[list[str], list[object]]:
        # Read every component of a mix in one SQLite snapshot, even for large path sets.
        if isinstance(layout_space_id, str):
            clauses = ["v.layout_space_id = ?"]
            params: list[object] = [layout_space_id]
        else:
            clauses = ["v.layout_space_id IN (SELECT value FROM json_each(?))"]
            params = [json.dumps(list(layout_space_id))]
        if paths is not None:
            clauses.append("v.path IN (SELECT value FROM json_each(?))")
            params.append(json.dumps(list(paths)))
        if roots:
            root_sql, root_params = _build_root_filter_sql(roots)
            clauses.append(root_sql)
            params.extend(root_params)
        return clauses, params

    def layout_stamps(
        self, space_ids: Sequence[str], paths: Sequence[str] | None, roots: Sequence[str] | None
    ) -> dict[str, float]:
        """Latest component stamp per complete path, without fetching vector blobs."""
        stamps, _ = self.layout_stamps_with_kinds(space_ids, paths, roots)
        return stamps

    def layout_stamps_with_kinds(
        self, space_ids: Sequence[str], paths: Sequence[str] | None, roots: Sequence[str] | None
    ) -> tuple[dict[str, float], list[str]]:
        """Latest component stamp and file kind per complete path, without vector blobs."""
        clauses, params = self._layout_filters(space_ids, paths, roots)
        rows = self._conn.execute(
            f"""
            SELECT v.path, MAX(v.updated_at), f.kind
            FROM file_vectors v JOIN files f ON f.path=v.path
            WHERE {" AND ".join(clauses)}
            GROUP BY v.path HAVING COUNT(*)=? ORDER BY v.path
        """,
            [*params, len(space_ids)],
        )
        stamps: dict[str, float] = {}
        kinds: list[str] = []
        for row in rows:
            stamps[str(row[0])] = float(row[1])
            kinds.append(str(row[2]))
        return stamps, kinds

    def load_vectors(
        self,
        *,
        layout_space_id: str | Sequence[str],
        paths: Sequence[str] | None = None,
        roots: Sequence[str] | None = None,
        kinds: Sequence[str] | None = None,
        since_updated_at: float | None = None,
        strict_embedding: bool = False,
    ) -> list[VectorRow]:
        """Load indexed layout vectors filtered by optional roots, kinds, and update cursor.

        Rows come in (path, space) order, sorted here rather than in SQL: a sort in SQL copies
        every selected vector blob into a temporary B-tree (#97), as for
        :meth:`load_unit_scoring_rows`. Python orders ``str`` by code point, as SQLite's BINARY
        collation orders the UTF-8 text the store writes. Without the SQL sort, SQLite reads the
        rows over many steps of ``fetchall()`` rather than in its first, so a write from another
        thread on this connection could land mid-read; today every store call runs on the
        event loop thread.
        """
        clauses, params = self._layout_filters(layout_space_id, paths, roots)
        if strict_embedding:
            clauses.append("v.decode_fallback = 0")
        if kinds:
            placeholders = ",".join("?" for _ in kinds)
            clauses.append(f"f.kind IN ({placeholders})")
            params.extend(kinds)
        if since_updated_at is not None:
            clauses.append("v.updated_at > ?")
            params.append(float(since_updated_at))

        sql = f"""
            SELECT f.path, f.root_path, f.kind, v.layout_space_id, v.dim, v.vector_blob,
                v.updated_at, v.source_sha256, v.unit_count
            FROM files f
            JOIN file_vectors v ON v.path = f.path
            WHERE {" AND ".join(clauses)}
        """
        rows = self._conn.execute(sql, params).fetchall()
        rows.sort(key=lambda row: (str(row["path"]), str(row["layout_space_id"])))
        out: list[VectorRow] = []
        for row in rows:
            vec = np.frombuffer(row["vector_blob"], dtype=np.float32).copy()
            out.append(
                VectorRow(
                    path=str(row["path"]),
                    root_path=str(row["root_path"]),
                    kind=str(row["kind"]),
                    layout_space_id=str(row["layout_space_id"]),
                    vector=vec,
                    updated_at=float(row["updated_at"]),
                    source_sha256=str(row["source_sha256"]),
                    unit_count=max(1, int(row["unit_count"])),
                )
            )
        return out

    def fts_search_paths(
        self,
        query: str,
        *,
        roots: Sequence[str] | None = None,
        kinds: Sequence[str] | None = None,
        limit: int = 100,
    ) -> dict[str, tuple[float, str]]:
        """Run exact-filename-first + FTS5 BM25 search, returning path -> (score, snippet)."""
        query_stripped = query.strip()
        if not query_stripped:
            return {}
        max_rows = max(1, int(limit))
        results: dict[str, tuple[float, str]] = {}

        # Stage 1: Unicode-casefolded exact filename or stem matches rank first.
        exact_clauses = ["(f.filename_cf = ? OR f.stem_cf = ?)"]
        q_cf = query_stripped.casefold()
        exact_params: list[object] = [q_cf, q_cf]
        if roots:
            root_sql, root_params = _build_root_filter_sql(roots)
            exact_clauses.append(root_sql)
            exact_params.extend(root_params)
        if kinds:
            placeholders = ",".join("?" for _ in kinds)
            exact_clauses.append(f"f.kind IN ({placeholders})")
            exact_params.extend(kinds)

        exact_sql = f"""
            SELECT f.path, fts_files.filename
            FROM files f
            JOIN fts_files ON fts_files.path = f.path
            WHERE {" AND ".join(exact_clauses)}
            ORDER BY f.path
            LIMIT ?
        """
        exact_params.append(max_rows)
        for row in self._conn.execute(exact_sql, exact_params).fetchall():
            results[str(row["path"])] = (1.0, str(row["filename"]))

        if len(results) >= max_rows:
            return results

        # Stage 2: FTS5 prefix BM25 matches with deterministic path tie-breaker.
        tokens = [
            "".join(ch for ch in raw if ch.isalnum() or ch in ("_", "-"))
            for raw in query_stripped.split()
        ]
        clean_tokens = [tok for tok in tokens if tok]
        if not clean_tokens:
            return results
        fts_expr = " OR ".join(f'"{tok}"*' for tok in clean_tokens)

        clauses = ["fts_files MATCH ?"]
        params: list[object] = [fts_expr]
        if roots:
            root_sql, root_params = _build_root_filter_sql(roots)
            clauses.append(root_sql)
            params.extend(root_params)
        if kinds:
            placeholders = ",".join("?" for _ in kinds)
            clauses.append(f"f.kind IN ({placeholders})")
            params.extend(kinds)

        sql = f"""
            SELECT f.path, fts_files.filename, bm25(fts_files) AS rank
            FROM fts_files
            JOIN files f ON f.path = fts_files.path
            WHERE {" AND ".join(clauses)}
            ORDER BY rank, f.path
            LIMIT ?
        """
        params.append(max_rows)
        try:
            rows = self._conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            return results

        for idx, row in enumerate(rows):
            path = str(row["path"])
            if path in results:
                continue
            if len(results) >= max_rows:
                break
            score = 0.55 + 0.40 / (1.0 + 0.15 * idx)
            results[path] = (score, str(row["filename"]))
        return results

    @staticmethod
    def _unit_vector_filters(
        layout_space_id: str, roots: Sequence[str] | None, kinds: Sequence[str] | None
    ) -> tuple[list[str], list[object]]:
        """Conditions on ``units u``, ``files f`` and ``unit_vectors uv``, with parameters."""
        clauses = ["uv.layout_space_id = ?"]
        params: list[object] = [layout_space_id]
        if roots:
            root_sql, root_params = _build_root_filter_sql(roots)
            clauses.append(root_sql)
            params.extend(root_params)
        if kinds:
            placeholders = ",".join("?" for _ in kinds)
            clauses.append(f"u.kind IN ({placeholders})")
            params.extend(kinds)
        return clauses, params

    def load_unit_vectors(
        self,
        *,
        layout_space_id: str,
        roots: Sequence[str] | None = None,
        kinds: Sequence[str] | None = None,
    ) -> list[UnitVectorRow]:
        """Load per-unit location metadata and single/multi-vector retrieval representations.

        Every column is read, text included; ranking reads :meth:`load_unit_scoring_rows`.
        """
        clauses, params = self._unit_vector_filters(layout_space_id, roots, kinds)
        sql = f"""
            SELECT
                u.unit_id, u.path, u.root_path, u.kind,
                u.page, u.box_json, u.start_sec, u.end_sec,
                u.text, u.transcript, u.caption,
                uv.layout_space_id, uv.model_id, uv.representation,
                uv.dim, uv.vector_blob, uv.multi_vector_blob
            FROM units u
            JOIN files f ON f.path = u.path
            JOIN unit_vectors uv ON uv.unit_id = u.unit_id
            WHERE {" AND ".join(clauses)}
            ORDER BY u.path, u.unit_index
        """
        rows = self._conn.execute(sql, params).fetchall()
        out: list[UnitVectorRow] = []
        for row in rows:
            box = _parse_box_json(row["box_json"])
            vec_blob = row["vector_blob"]
            vec = np.frombuffer(vec_blob, dtype=np.float32).copy() if vec_blob is not None else None
            mv_blob = (
                bytes(row["multi_vector_blob"]) if row["multi_vector_blob"] is not None else None
            )
            out.append(
                UnitVectorRow(
                    unit_id=str(row["unit_id"]),
                    path=str(row["path"]),
                    root_path=str(row["root_path"]),
                    kind=str(row["kind"]),
                    page=int(row["page"]) if row["page"] is not None else None,
                    box=box,
                    start_sec=float(row["start_sec"]) if row["start_sec"] is not None else None,
                    end_sec=float(row["end_sec"]) if row["end_sec"] is not None else None,
                    text=str(row["text"]),
                    transcript=str(row["transcript"]),
                    caption=str(row["caption"]),
                    layout_space_id=str(row["layout_space_id"]),
                    model_id=str(row["model_id"]),
                    representation=str(row["representation"]),
                    dim=int(row["dim"]),
                    vector=vec,
                    multi_vector_blob=mv_blob,
                )
            )
        return out

    def load_unit_scoring_rows(
        self,
        *,
        layout_space_id: str,
        roots: Sequence[str] | None = None,
        kinds: Sequence[str] | None = None,
    ) -> list[UnitScoringRow]:
        """Load the units :meth:`load_unit_vectors` would, in its order, without their text.

        Units of one path that share a ``unit_index``, which indexing never writes, come in
        ``unit_id`` order here and in no set order there.

        The units' columns read here come before their text in the row, so a unit's long
        text is not read. Rows are sorted here rather than in SQL: a sort in SQL copies every
        selected multi-vector blob into a temporary B-tree, and took most of the time (#92).
        Python orders ``str`` by code point, as SQLite's BINARY collation orders UTF-8.
        """
        clauses, params = self._unit_vector_filters(layout_space_id, roots, kinds)
        rows = self._conn.execute(
            f"""
            SELECT
                u.unit_id, u.path, u.kind, u.unit_index,
                u.page, u.box_json, u.start_sec, u.end_sec,
                uv.dim, uv.vector_blob, uv.multi_vector_blob
            FROM units u
            JOIN files f ON f.path = u.path
            JOIN unit_vectors uv ON uv.unit_id = u.unit_id
            WHERE {" AND ".join(clauses)}
            """,
            params,
        ).fetchall()
        rows.sort(key=lambda row: (str(row["path"]), int(row["unit_index"]), str(row["unit_id"])))
        return [
            UnitScoringRow(
                unit_id=str(row["unit_id"]),
                path=str(row["path"]),
                kind=str(row["kind"]),
                page=int(row["page"]) if row["page"] is not None else None,
                box=_parse_box_json(row["box_json"]),
                start_sec=float(row["start_sec"]) if row["start_sec"] is not None else None,
                end_sec=float(row["end_sec"]) if row["end_sec"] is not None else None,
                dim=int(row["dim"]),
                vector=(
                    np.frombuffer(row["vector_blob"], dtype=np.float32).copy()
                    if row["vector_blob"] is not None
                    else None
                ),
                multi_vector_blob=(
                    bytes(row["multi_vector_blob"])
                    if row["multi_vector_blob"] is not None
                    else None
                ),
            )
            for row in rows
        ]

    def unit_texts(self, unit_ids: Iterable[str]) -> dict[str, str]:
        """The text of each unit in ``unit_ids`` that still exists."""
        ids = list(unit_ids)
        if not ids:
            return {}
        rows = self._conn.execute(
            "SELECT unit_id, text FROM units WHERE unit_id IN (SELECT value FROM json_each(?))",
            (json.dumps(ids),),
        )
        return {str(row["unit_id"]): str(row["text"]) for row in rows}

    def list_indexed_files_by_kind(
        self,
        layout_space_id: str,
        kinds: Sequence[str],
        *,
        roots: Sequence[str] | None = None,
    ) -> list[IndexedMediaFileRow]:
        """List indexed files of the given kinds and layout, optionally scoped to roots."""
        if not kinds:
            return []
        clauses = ["fv.layout_space_id = ?"]
        params: list[object] = [layout_space_id]
        placeholders = ",".join("?" for _ in kinds)
        clauses.append(f"f.kind IN ({placeholders})")
        params.extend(kinds)
        if roots:
            root_sql, root_params = _build_root_filter_sql(roots)
            clauses.append(root_sql)
            params.extend(root_params)

        sql = f"""
            SELECT
                f.path, f.root_path, f.kind, f.width, f.height,
                fv.layout_space_id, fv.source_size, fv.source_mtime_ns, fv.source_sha256,
                fv.pipeline_sig, fv.extraction_key, fv.decode_fallback,
                fv.updated_at, f.indexed_at
            FROM file_vectors fv
            JOIN files f ON f.path = fv.path
            WHERE {" AND ".join(clauses)}
            ORDER BY f.path
        """
        rows = self._conn.execute(sql, params).fetchall()
        out: list[IndexedMediaFileRow] = []
        for row in rows:
            out.append(
                IndexedMediaFileRow(
                    path=str(row["path"]),
                    root_path=str(row["root_path"]),
                    size=int(row["source_size"]),
                    mtime_ns=int(row["source_mtime_ns"]),
                    file_sha256=str(row["source_sha256"]),
                    kind=str(row["kind"]),
                    width=int(row["width"]) if row["width"] is not None else None,
                    height=int(row["height"]) if row["height"] is not None else None,
                    layout_space_id=str(row["layout_space_id"]),
                    pipeline_sig=str(row["pipeline_sig"]),
                    extraction_key=str(row["extraction_key"]),
                    decode_fallback=bool(row["decode_fallback"]),
                    updated_at=float(row["updated_at"]),
                    indexed_at=float(row["indexed_at"]),
                )
            )
        return out

    def get_file_units_with_vectors(self, path: str, layout_space_id: str) -> list[UnitRecord]:
        """Return all stored units for ``path`` ordered numerically by ``unit_index``."""
        rows = self._conn.execute(
            """
            SELECT
                u.unit_id, u.kind, u.unit_index, u.page, u.box_json,
                u.start_sec, u.end_sec, u.char_start, u.char_end,
                u.text, u.transcript, u.features_json, u.caption,
                uv.dim, uv.vector_blob, uv.multi_vector_blob
            FROM units u
            LEFT JOIN unit_vectors uv
                ON uv.unit_id = u.unit_id AND uv.layout_space_id = ?
            WHERE u.path = ?
            ORDER BY u.unit_index ASC, u.unit_id ASC
            """,
            (layout_space_id, path),
        ).fetchall()
        out: list[UnitRecord] = []
        for row in rows:
            box = _parse_box_json(row["box_json"])
            vec_blob = row["vector_blob"]
            vec = np.frombuffer(vec_blob, dtype=np.float32).copy() if vec_blob is not None else None
            mv_blob = row["multi_vector_blob"]
            mv: MultiVectorRecord | None = None
            if mv_blob is not None and row["dim"] is not None:
                mv = MultiVectorRecord.from_bytes(bytes(mv_blob), dim=int(row["dim"]))
            out.append(
                UnitRecord(
                    unit_id=str(row["unit_id"]),
                    kind=str(row["kind"]),
                    unit_index=int(row["unit_index"]),
                    page=int(row["page"]) if row["page"] is not None else None,
                    box=box,
                    start_sec=float(row["start_sec"]) if row["start_sec"] is not None else None,
                    end_sec=float(row["end_sec"]) if row["end_sec"] is not None else None,
                    char_start=int(row["char_start"]) if row["char_start"] is not None else None,
                    char_end=int(row["char_end"]) if row["char_end"] is not None else None,
                    text=str(row["text"]),
                    transcript=str(row["transcript"]),
                    features_json=(
                        str(row["features_json"]) if row["features_json"] is not None else None
                    ),
                    caption=str(row["caption"]),
                    vector=vec,
                    multi_vector=mv,
                )
            )
        return out

    def check_file_vector_snapshot(self, snapshot: IndexedMediaFileRow) -> bool:
        """Check the layout vector and the shared file/unit write timestamp."""
        return (
            self._conn.execute(
                """
            SELECT 1 FROM file_vectors v JOIN files f ON f.path = v.path
            WHERE v.path = ? AND v.layout_space_id = ?
              AND v.source_size = ? AND v.source_mtime_ns = ? AND v.source_sha256 = ?
              AND v.pipeline_sig = ? AND v.updated_at = ? AND f.indexed_at = ?
            """,
                (
                    snapshot.path,
                    snapshot.layout_space_id,
                    snapshot.size,
                    snapshot.mtime_ns,
                    snapshot.file_sha256,
                    snapshot.pipeline_sig,
                    snapshot.updated_at,
                    snapshot.indexed_at,
                ),
            ).fetchone()
            is not None
        )

    def fts_search_units(
        self,
        query: str,
        *,
        roots: Sequence[str] | None = None,
        kinds: Sequence[str] | None = None,
        limit: int = 100,
    ) -> list[FtsUnitHit]:
        """Exact filename first, then FTS5 BM25 over multimodal units with <mark> snippets."""
        query_stripped = query.strip()
        if not query_stripped:
            return []
        max_rows = max(1, int(limit))
        hits: list[FtsUnitHit] = []
        seen_keys: set[tuple[str, str | None]] = set()
        exact_paths: set[str] = set()

        # Stage 1: Unicode-casefolded exact filename or stem matches rank first (score=1.0).
        exact_clauses = ["(f.filename_cf = ? OR f.stem_cf = ?)"]
        q_cf = query_stripped.casefold()
        exact_params: list[object] = [q_cf, q_cf]
        if roots:
            root_sql, root_params = _build_root_filter_sql(roots)
            exact_clauses.append(root_sql)
            exact_params.extend(root_params)
        if kinds:
            placeholders = ",".join("?" for _ in kinds)
            exact_clauses.append(f"f.kind IN ({placeholders})")
            exact_params.extend(kinds)

        exact_sql = f"""
            SELECT f.path, f.kind, fts_files.filename
            FROM files f
            JOIN fts_files ON fts_files.path = f.path
            WHERE {" AND ".join(exact_clauses)}
            ORDER BY f.path
            LIMIT ?
        """
        exact_params.append(max_rows)
        for row in self._conn.execute(exact_sql, exact_params).fetchall():
            path = str(row["path"])
            filename = str(row["filename"])
            exact_paths.add(path)
            seen_keys.add((path, None))
            hits.append(
                FtsUnitHit(
                    unit_id=None,
                    path=path,
                    kind=str(row["kind"]),
                    score=1.0,
                    page=None,
                    box=None,
                    time_range=None,
                    snippet=f"<mark>{filename}</mark>",
                )
            )

        if len(hits) >= max_rows:
            return hits[:max_rows]

        # Stage 2: FTS5 unit search (AND match first for multi-word precision, then OR fallback).
        tokens = [
            "".join(ch for ch in raw if ch.isalnum() or ch in ("_", "-"))
            for raw in query_stripped.split()
        ]
        clean_tokens = [tok for tok in tokens if tok]
        if not clean_tokens:
            return hits

        exprs: list[tuple[str, float]] = []
        if len(clean_tokens) > 1:
            exprs.append((" AND ".join(f'"{tok}"*' for tok in clean_tokens), 0.96))
        exprs.append((" OR ".join(f'"{tok}"*' for tok in clean_tokens), 0.88))

        for fts_expr, ceiling in exprs:
            if len(hits) >= max_rows:
                break
            clauses = ["fts_units MATCH ?"]
            params: list[object] = [fts_expr]
            if roots:
                root_sql, root_params = _build_root_filter_sql(roots)
                clauses.append(root_sql)
                params.extend(root_params)
            if kinds:
                placeholders = ",".join("?" for _ in kinds)
                clauses.append(f"u.kind IN ({placeholders})")
                params.extend(kinds)

            sql = f"""
                SELECT
                    u.unit_id, u.path, u.kind,
                    u.page, u.box_json, u.start_sec, u.end_sec,
                    snippet(fts_units, -1, '<mark>', '</mark>', '…', 20) AS snip,
                    bm25(fts_units, 0.0, 0.0, 2.0, 1.0, 1.5, 1.2) AS rank
                FROM fts_units
                JOIN units u ON u.unit_id = fts_units.unit_id
                JOIN files f ON f.path = u.path
                WHERE {" AND ".join(clauses)}
                ORDER BY rank, u.path, u.unit_index
                LIMIT ?
            """
            params.append(max_rows)
            try:
                rows = self._conn.execute(sql, params).fetchall()
            except sqlite3.OperationalError:
                continue

            for idx, row in enumerate(rows):
                if len(hits) >= max_rows:
                    break
                uid = str(row["unit_id"])
                path = str(row["path"])
                if path in exact_paths or (path, uid) in seen_keys:
                    continue
                seen_keys.add((path, uid))
                box = _parse_box_json(row["box_json"])
                time_range: tuple[float, float] | None = None
                if row["start_sec"] is not None and row["end_sec"] is not None:
                    time_range = (float(row["start_sec"]), float(row["end_sec"]))
                score = 0.55 + (ceiling - 0.55) / (1.0 + 0.15 * idx)
                snip = str(row["snip"]) if row["snip"] else Path(path).name
                hits.append(
                    FtsUnitHit(
                        unit_id=uid,
                        path=path,
                        kind=str(row["kind"]),
                        score=score,
                        page=int(row["page"]) if row["page"] is not None else None,
                        box=box,
                        time_range=time_range,
                        snippet=snip,
                    )
                )

        # Stage 3: Fallback to legacy fts_files for rows without unit entries.
        if len(hits) < max_rows:
            legacy = self.fts_search_paths(query, roots=roots, kinds=kinds, limit=max_rows)
            seen_paths = {h.path for h in hits}
            for path, (score, snip) in legacy.items():
                if len(hits) >= max_rows:
                    break
                if path in seen_paths:
                    continue
                kind_row = self._conn.execute(
                    "SELECT kind FROM files WHERE path = ?", (path,)
                ).fetchone()
                hits.append(
                    FtsUnitHit(
                        unit_id=None,
                        path=path,
                        kind=str(kind_row["kind"]) if kind_row is not None else "image",
                        score=score,
                        page=None,
                        box=None,
                        time_range=None,
                        snippet=snip,
                    )
                )

        return hits[:max_rows]

    def get_ephemeral_vectors(
        self,
        digests: Iterable[str],
        layout_space_id: str,
    ) -> dict[str, np.ndarray]:
        """Load cached ephemeral vectors keyed by (file_sha256, layout_space_id)."""
        with_counts = self.get_ephemeral_vectors_with_counts(digests, layout_space_id)
        return {digest: vec for digest, (vec, _) in with_counts.items()}

    def get_ephemeral_vectors_with_counts(
        self,
        digests: Iterable[str],
        layout_space_id: str,
    ) -> dict[str, tuple[np.ndarray, int]]:
        """Load cached ephemeral ``(vector, unit_count)`` pairs keyed by file_sha256."""
        digest_list = list(dict.fromkeys(digests))
        if not digest_list:
            return {}
        out: dict[str, tuple[np.ndarray, int]] = {}
        # Chunk bind parameters below SQLite's SQLITE_MAX_VARIABLE_NUMBER limit.
        batch_size = 500
        for start in range(0, len(digest_list), batch_size):
            batch = digest_list[start : start + batch_size]
            placeholders = ",".join("?" for _ in batch)
            rows = self._conn.execute(
                f"""
                SELECT file_sha256, vector_blob, unit_count
                FROM ephemeral_vectors
                WHERE layout_space_id = ? AND file_sha256 IN ({placeholders})
                """,
                [layout_space_id, *batch],
            ).fetchall()
            for row in rows:
                out[str(row["file_sha256"])] = (
                    np.frombuffer(row["vector_blob"], dtype=np.float32).copy(),
                    int(row["unit_count"]),
                )
        return out

    def put_ephemeral_vector(
        self,
        *,
        digest: str,
        layout_space_id: str,
        vector: np.ndarray,
        unit_count: int = 1,
    ) -> None:
        """Persist an ephemeral ad-hoc embedding without polluting indexed folders."""
        self.put_ephemeral_vectors([(digest, layout_space_id, vector, unit_count)])

    def put_ephemeral_vectors(
        self,
        entries: Sequence[tuple[str, str, np.ndarray, int]],
    ) -> None:
        """Persist a batch of ephemeral ad-hoc embeddings in a single SQLite transaction."""
        self._refuse_open_transaction()
        if not entries:
            return
        now = time.time()
        rows = []
        for digest, layout_space_id, vector, unit_count in entries:
            vec_f32 = np.asarray(vector, dtype=np.float32)
            rows.append(
                (
                    digest,
                    layout_space_id,
                    int(vec_f32.shape[0]),
                    vec_f32.tobytes(),
                    now,
                    max(1, int(unit_count)),
                )
            )
        with self._conn:
            self._conn.executemany(
                """
                INSERT INTO ephemeral_vectors (
                    file_sha256, layout_space_id, dim, vector_blob, created_at, unit_count
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(file_sha256, layout_space_id) DO UPDATE SET
                    dim = excluded.dim,
                    vector_blob = excluded.vector_blob,
                    created_at = excluded.created_at,
                    unit_count = excluded.unit_count
                """,
                rows,
            )

    def _match_file_vector_row(
        self,
        *,
        path: str,
        layout_space_id: str,
        expected_sha256: str,
        pipeline_sig: str = "",
        extraction_key: str | None = None,
        require_real_decode: bool = False,
    ) -> sqlite3.Row | None:
        """Fetch a matching ``file_vectors`` row verifying digest, pipeline, and provenance."""
        clauses = [
            "path = ?",
            "layout_space_id = ?",
            "source_sha256 = ?",
            "pipeline_sig = ?",
            "NOT EXISTS (SELECT 1 FROM alpha_unchecked_vectors AS a"
            " WHERE a.path = file_vectors.path"
            " AND a.layout_space_id = file_vectors.layout_space_id)",
        ]
        params: list[object] = [path, layout_space_id, expected_sha256, pipeline_sig]
        if extraction_key is not None:
            clauses.append("extraction_key = ?")
            params.append(extraction_key)
        if require_real_decode:
            clauses.append("decode_fallback = 0")
        row: sqlite3.Row | None = self._conn.execute(
            f"SELECT vector_blob FROM file_vectors WHERE {' AND '.join(clauses)}",
            params,
        ).fetchone()
        return row

    def get_file_vector_by_sha256(
        self,
        *,
        path: str,
        layout_space_id: str,
        expected_sha256: str,
        pipeline_sig: str = "",
        extraction_key: str | None = None,
        require_real_decode: bool = False,
    ) -> tuple[np.ndarray, int] | None:
        """Return ``(vector, unit_count)`` for an indexed file with matching stored units."""
        row = self._match_file_vector_row(
            path=path,
            layout_space_id=layout_space_id,
            expected_sha256=expected_sha256,
            pipeline_sig=pipeline_sig,
            extraction_key=extraction_key,
            require_real_decode=require_real_decode,
        )
        if row is None:
            return None
        unit_clauses = ["u.path = ?", "u.source_sha256 = ?", "uv.layout_space_id = ?"]
        unit_params: list[object] = [path, expected_sha256, layout_space_id]
        if extraction_key is not None:
            unit_clauses.append("u.extraction_key = ?")
            unit_params.append(extraction_key)
        cnt_row = self._conn.execute(
            f"""
            SELECT COUNT(*) AS n
            FROM units u
            JOIN unit_vectors uv ON uv.unit_id = u.unit_id
            WHERE {" AND ".join(unit_clauses)}
            """,
            unit_params,
        ).fetchone()
        unit_count = int(cnt_row["n"]) if cnt_row is not None else 0
        if unit_count <= 0:
            return None
        vec = np.frombuffer(row["vector_blob"], dtype=np.float32).copy()
        return vec, unit_count

    def load_units_for_file(
        self,
        *,
        path: str,
        layout_space_id: str,
        expected_sha256: str,
        pipeline_sig: str = "",
        extraction_key: str | None = None,
        require_real_decode: bool = False,
    ) -> list[UnitVectorRow] | None:
        """Load stored unit vectors for one file if its indexed sha256 and provenance match."""
        meta = self._match_file_vector_row(
            path=path,
            layout_space_id=layout_space_id,
            expected_sha256=expected_sha256,
            pipeline_sig=pipeline_sig,
            extraction_key=extraction_key,
            require_real_decode=require_real_decode,
        )
        if meta is None:
            return None
        unit_clauses = ["u.path = ?", "u.source_sha256 = ?", "uv.layout_space_id = ?"]
        unit_params: list[object] = [path, expected_sha256, layout_space_id]
        if extraction_key is not None:
            unit_clauses.append("u.extraction_key = ?")
            unit_params.append(extraction_key)
        rows = self._conn.execute(
            f"""
            SELECT
                u.unit_id, u.path, u.root_path, u.kind,
                u.page, u.box_json, u.start_sec, u.end_sec,
                u.text, u.transcript, u.caption,
                uv.layout_space_id, uv.model_id, uv.representation,
                uv.dim, uv.vector_blob, uv.multi_vector_blob
            FROM units u
            JOIN unit_vectors uv ON uv.unit_id = u.unit_id
            WHERE {" AND ".join(unit_clauses)}
            ORDER BY u.unit_index
            """,
            unit_params,
        ).fetchall()
        if not rows:
            return None
        out: list[UnitVectorRow] = []
        for row in rows:
            box = _parse_box_json(row["box_json"])
            vec_blob = row["vector_blob"]
            vec = np.frombuffer(vec_blob, dtype=np.float32).copy() if vec_blob is not None else None
            mv_blob = (
                bytes(row["multi_vector_blob"]) if row["multi_vector_blob"] is not None else None
            )
            out.append(
                UnitVectorRow(
                    unit_id=str(row["unit_id"]),
                    path=str(row["path"]),
                    root_path=str(row["root_path"]),
                    kind=str(row["kind"]),
                    page=int(row["page"]) if row["page"] is not None else None,
                    box=box,
                    start_sec=float(row["start_sec"]) if row["start_sec"] is not None else None,
                    end_sec=float(row["end_sec"]) if row["end_sec"] is not None else None,
                    text=str(row["text"]),
                    transcript=str(row["transcript"]),
                    caption=str(row["caption"]),
                    layout_space_id=str(row["layout_space_id"]),
                    model_id=str(row["model_id"]),
                    representation=str(row["representation"]),
                    dim=int(row["dim"]),
                    vector=vec,
                    multi_vector_blob=mv_blob,
                )
            )
        return out

    def upsert_v2_variant(
        self,
        *,
        sha256: str,
        layout_space_id: str,
        extraction_key: str,
        vector: np.ndarray,
        units: Sequence[UnitRecord],
        source_path: str = "",
        model_id: str = "",
        representation: str = "single_vector",
        decode_fallback: bool = False,
    ) -> None:
        """Persist one v2 extraction variant atomically without mutating v1 tables.

        File vector, unit metadata, unit vectors, and multi-vectors are all scoped under the
        unified ``(file_sha256, layout_space_id, extraction_key)`` identity so distinct pools,
        custom encoders, or extraction settings never overwrite v1 rows or each other.
        """
        self._refuse_open_transaction()
        if not units:
            raise ValueError("v2 variant persistence requires at least one unit")
        vec_f32 = np.asarray(vector, dtype=np.float32)
        blob = vec_f32.tobytes()
        dim = int(vec_f32.shape[0])
        unit_count = len(units)

        unit_rows: list[tuple[object, ...]] = []
        for pos, unit in enumerate(units):
            if source_path and unit.unit_id.startswith(source_path):
                unit_suffix = unit.unit_id[len(source_path) :]
                path_prefixed = True
            else:
                unit_suffix = unit.unit_id
                path_prefixed = False

            u_vec_blob: bytes | None = None
            u_mv_blob: bytes | None = None
            u_dim = dim
            u_repr = representation
            if unit.multi_vector is not None:
                u_mv_blob = unit.multi_vector.to_bytes()
                u_dim = unit.multi_vector.dim
                u_repr = "multi_vector_int8"
            if unit.vector is not None:
                u_f32 = np.asarray(unit.vector, dtype=np.float32)
                u_vec_blob = u_f32.tobytes()
                if u_mv_blob is None:
                    u_dim = int(u_f32.shape[0])
            elif u_mv_blob is None:
                u_vec_blob = blob

            unit_meta = {
                "unit_suffix": unit_suffix,
                "path_prefixed": path_prefixed,
                "kind": unit.kind,
                "unit_index": unit.unit_index,
                "page": unit.page,
                "box": list(unit.box) if unit.box is not None else None,
                "start_sec": unit.start_sec,
                "end_sec": unit.end_sec,
                "char_start": unit.char_start,
                "char_end": unit.char_end,
                "text": unit.text,
                "transcript": unit.transcript,
                "features_json": unit.features_json,
                "caption": unit.caption,
                "model_id": model_id,
                "representation": u_repr,
            }
            unit_rows.append(
                (
                    sha256,
                    layout_space_id,
                    extraction_key,
                    pos,
                    json.dumps(unit_meta, ensure_ascii=True),
                    u_dim,
                    u_vec_blob,
                    u_mv_blob,
                )
            )

        with self._write_transaction() as now:
            self._conn.execute(
                """
                DELETE FROM v2_variant_units
                WHERE file_sha256 = ? AND layout_space_id = ? AND extraction_key = ?
                """,
                (sha256, layout_space_id, extraction_key),
            )
            self._conn.execute(
                """
                INSERT INTO v2_variant_vectors (
                    file_sha256, layout_space_id, extraction_key, dim, vector_blob,
                    unit_count, decode_fallback, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(file_sha256, layout_space_id, extraction_key) DO UPDATE SET
                    dim = excluded.dim,
                    vector_blob = excluded.vector_blob,
                    unit_count = excluded.unit_count,
                    decode_fallback = excluded.decode_fallback,
                    updated_at = excluded.updated_at
                """,
                (
                    sha256,
                    layout_space_id,
                    extraction_key,
                    dim,
                    blob,
                    unit_count,
                    int(decode_fallback),
                    now,
                ),
            )
            self._conn.executemany(
                """
                INSERT INTO v2_variant_units (
                    file_sha256, layout_space_id, extraction_key, unit_index,
                    unit_json, dim, vector_blob, multi_vector_blob
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                unit_rows,
            )

    def get_v2_variant_vector(
        self,
        *,
        sha256: str,
        layout_space_id: str,
        extraction_key: str,
        require_real_decode: bool = True,
    ) -> tuple[np.ndarray, int] | None:
        """Return ``(vector, unit_count)`` for a persisted v2 variant in one SQLite snapshot."""
        clauses = [
            "v.file_sha256 = ?",
            "v.layout_space_id = ?",
            "v.extraction_key = ?",
            "v.unit_count > 0",
        ]
        params: list[object] = [sha256, layout_space_id, extraction_key]
        if require_real_decode:
            clauses.append("v.decode_fallback = 0")
        row = self._conn.execute(
            f"""
            SELECT v.vector_blob, v.unit_count, COUNT(u.unit_index) AS actual_units
            FROM v2_variant_vectors AS v
            LEFT JOIN v2_variant_units AS u
                ON u.file_sha256 = v.file_sha256
                AND u.layout_space_id = v.layout_space_id
                AND u.extraction_key = v.extraction_key
            WHERE {" AND ".join(clauses)}
            GROUP BY v.file_sha256, v.layout_space_id, v.extraction_key
            """,
            params,
        ).fetchone()
        if row is None:
            return None
        unit_count = int(row["unit_count"])
        if int(row["actual_units"]) != unit_count:
            return None
        vec = np.frombuffer(row["vector_blob"], dtype=np.float32).copy()
        return vec, unit_count

    def load_v2_variant_units(
        self,
        *,
        sha256: str,
        layout_space_id: str,
        extraction_key: str,
        path: str = "",
        require_real_decode: bool = True,
    ) -> tuple[np.ndarray, list[UnitVectorRow]] | None:
        """Load file vector and unit rows for one exact v2 variant in a single SQLite snapshot."""
        clauses = [
            "v.file_sha256 = ?",
            "v.layout_space_id = ?",
            "v.extraction_key = ?",
            "v.unit_count > 0",
        ]
        params: list[object] = [sha256, layout_space_id, extraction_key]
        if require_real_decode:
            clauses.append("v.decode_fallback = 0")
        rows = self._conn.execute(
            f"""
            SELECT
                v.vector_blob AS file_vector_blob,
                v.unit_count AS expected_units,
                u.unit_json,
                u.dim,
                u.vector_blob,
                u.multi_vector_blob
            FROM v2_variant_vectors AS v
            JOIN v2_variant_units AS u
                ON u.file_sha256 = v.file_sha256
                AND u.layout_space_id = v.layout_space_id
                AND u.extraction_key = v.extraction_key
            WHERE {" AND ".join(clauses)}
            ORDER BY u.unit_index
            """,
            params,
        ).fetchall()
        if not rows or len(rows) != int(rows[0]["expected_units"]):
            return None

        file_vec = np.frombuffer(rows[0]["file_vector_blob"], dtype=np.float32).copy()
        out: list[UnitVectorRow] = []
        for row in rows:
            meta = json.loads(str(row["unit_json"]))
            unit_suffix = str(meta.get("unit_suffix", ""))
            path_prefixed = bool(meta.get("path_prefixed", False))
            unit_id = f"{path}{unit_suffix}" if (path_prefixed and path) else unit_suffix
            raw_box = meta.get("box")
            box: tuple[float, float, float, float] | None = None
            if isinstance(raw_box, list) and len(raw_box) == 4:
                box = (
                    float(raw_box[0]),
                    float(raw_box[1]),
                    float(raw_box[2]),
                    float(raw_box[3]),
                )
            vec_blob = row["vector_blob"]
            vec = np.frombuffer(vec_blob, dtype=np.float32).copy() if vec_blob is not None else None
            mv_blob = (
                bytes(row["multi_vector_blob"]) if row["multi_vector_blob"] is not None else None
            )
            page_val = meta.get("page")
            start_val = meta.get("start_sec")
            end_val = meta.get("end_sec")
            out.append(
                UnitVectorRow(
                    unit_id=unit_id,
                    path=path,
                    root_path="",
                    kind=str(meta.get("kind", "")),
                    page=int(page_val) if page_val is not None else None,
                    box=box,
                    start_sec=float(start_val) if start_val is not None else None,
                    end_sec=float(end_val) if end_val is not None else None,
                    text=str(meta.get("text", "")),
                    transcript=str(meta.get("transcript", "")),
                    caption=str(meta.get("caption", "")),
                    layout_space_id=layout_space_id,
                    model_id=str(meta.get("model_id", "")),
                    representation=str(meta.get("representation", "single_vector")),
                    dim=int(row["dim"]),
                    vector=vec,
                    multi_vector_blob=mv_blob,
                )
            )
        return file_vec, out

    def load_throughput_rates(self) -> dict[tuple[str, str, str], ThroughputRate]:
        """Load persisted EWMA throughput rates keyed by ``(pipeline_key, device, kind)``."""
        rows = self._conn.execute(
            """
            SELECT
                pipeline_key,
                device,
                kind,
                bytes_per_sec,
                files_per_sec,
                sample_files,
                sample_bytes,
                updated_at
            FROM throughput_rates
            """
        ).fetchall()
        out: dict[tuple[str, str, str], ThroughputRate] = {}
        for row in rows:
            raw_bps = row["bytes_per_sec"]
            raw_fps = row["files_per_sec"]
            bps = (
                float(raw_bps)
                if raw_bps is not None and math.isfinite(float(raw_bps)) and float(raw_bps) > 0.0
                else None
            )
            fps = (
                float(raw_fps)
                if raw_fps is not None and math.isfinite(float(raw_fps)) and float(raw_fps) > 0.0
                else None
            )
            if bps is None and fps is None:
                continue
            rate = ThroughputRate(
                pipeline_key=str(row["pipeline_key"]),
                device=str(row["device"]),
                kind=str(row["kind"]),
                bytes_per_sec=bps,
                files_per_sec=fps,
                sample_files=max(0, int(row["sample_files"])),
                sample_bytes=max(0, int(row["sample_bytes"])),
                updated_at=float(row["updated_at"]),
            )
            out[(rate.pipeline_key, rate.device, rate.kind)] = rate
        return out

    def upsert_throughput_rates(self, rates: Sequence[ThroughputRate]) -> None:
        """Persist one or more EWMA throughput rows in a single atomic transaction."""
        self._refuse_open_transaction()
        rows_to_write: list[tuple[str, str, str, float | None, float | None, int, int]] = []
        for rate in rates:
            bps = (
                float(rate.bytes_per_sec)
                if rate.bytes_per_sec is not None
                and math.isfinite(rate.bytes_per_sec)
                and rate.bytes_per_sec > 0.0
                else None
            )
            fps = (
                float(rate.files_per_sec)
                if rate.files_per_sec is not None
                and math.isfinite(rate.files_per_sec)
                and rate.files_per_sec > 0.0
                else None
            )
            if bps is None and fps is None:
                continue
            rows_to_write.append(
                (
                    rate.pipeline_key,
                    rate.device,
                    rate.kind,
                    bps,
                    fps,
                    max(0, int(rate.sample_files)),
                    max(0, int(rate.sample_bytes)),
                )
            )
        if not rows_to_write:
            return
        with self._write_transaction() as now:
            self._conn.executemany(
                """
                INSERT INTO throughput_rates(
                    pipeline_key,
                    device,
                    kind,
                    bytes_per_sec,
                    files_per_sec,
                    sample_files,
                    sample_bytes,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(pipeline_key, device, kind) DO UPDATE SET
                    bytes_per_sec = excluded.bytes_per_sec,
                    files_per_sec = excluded.files_per_sec,
                    sample_files = excluded.sample_files,
                    sample_bytes = excluded.sample_bytes,
                    updated_at = excluded.updated_at
                """,
                [(*row, now) for row in rows_to_write],
            )

    def merge_throughput_rates(self, deltas: Sequence[ThroughputRateDelta]) -> list[ThroughputRate]:
        """Atomically merge associative EWMA deltas into ``throughput_rates``.

        Reads each existing row inside ``BEGIN IMMEDIATE`` so concurrent writers combine their
        sample counts and preserve exact per-observation EWMA decay regardless of flush timing.
        """
        self._refuse_open_transaction()
        valid_deltas: list[ThroughputRateDelta] = []
        for delta in deltas:
            has_bps = (
                delta.bps_init is not None
                and math.isfinite(delta.bps_init)
                and delta.bps_init > 0.0
                and math.isfinite(delta.bps_decay)
                and 0.0 <= delta.bps_decay < 1.0
                and math.isfinite(delta.bps_num)
                and delta.bps_num > 0.0
            )
            has_fps = (
                delta.fps_init is not None
                and math.isfinite(delta.fps_init)
                and delta.fps_init > 0.0
                and math.isfinite(delta.fps_decay)
                and 0.0 <= delta.fps_decay < 1.0
                and math.isfinite(delta.fps_num)
                and delta.fps_num > 0.0
            )
            if not has_bps and not has_fps:
                continue
            valid_deltas.append(
                ThroughputRateDelta(
                    pipeline_key=delta.pipeline_key,
                    device=delta.device,
                    kind=delta.kind,
                    bps_init=float(delta.bps_init) if has_bps and delta.bps_init else None,
                    bps_decay=float(delta.bps_decay) if has_bps else 1.0,
                    bps_num=float(delta.bps_num) if has_bps else 0.0,
                    fps_init=float(delta.fps_init) if has_fps and delta.fps_init else None,
                    fps_decay=float(delta.fps_decay) if has_fps else 1.0,
                    fps_num=float(delta.fps_num) if has_fps else 0.0,
                    sample_files=max(0, int(delta.sample_files)),
                    sample_bytes=max(0, int(delta.sample_bytes)),
                )
            )
        if not valid_deltas:
            return []
        merged_out: list[ThroughputRate] = []
        with self._write_transaction() as now:
            for d in valid_deltas:
                row = self._conn.execute(
                    """
                    SELECT bytes_per_sec, files_per_sec, sample_files, sample_bytes
                    FROM throughput_rates
                    WHERE pipeline_key = ? AND device = ? AND kind = ?
                    """,
                    (d.pipeline_key, d.device, d.kind),
                ).fetchone()
                if row is None:
                    new_bps = d.bps_init
                    new_fps = d.fps_init
                    total_files = d.sample_files
                    total_bytes = d.sample_bytes
                else:
                    raw_db_bps = row["bytes_per_sec"]
                    raw_db_fps = row["files_per_sec"]
                    db_bps = (
                        float(raw_db_bps)
                        if raw_db_bps is not None
                        and math.isfinite(float(raw_db_bps))
                        and float(raw_db_bps) > 0.0
                        else None
                    )
                    db_fps = (
                        float(raw_db_fps)
                        if raw_db_fps is not None
                        and math.isfinite(float(raw_db_fps))
                        and float(raw_db_fps) > 0.0
                        else None
                    )
                    db_files = max(0, int(row["sample_files"]))
                    db_bytes = max(0, int(row["sample_bytes"]))
                    total_files = db_files + d.sample_files
                    total_bytes = db_bytes + d.sample_bytes
                    if d.bps_init is not None:
                        new_bps = (
                            d.bps_decay * db_bps + d.bps_num if db_bps is not None else d.bps_init
                        )
                    else:
                        new_bps = db_bps
                    if d.fps_init is not None:
                        new_fps = (
                            d.fps_decay * db_fps + d.fps_num if db_fps is not None else d.fps_init
                        )
                    else:
                        new_fps = db_fps
                self._conn.execute(
                    """
                    INSERT INTO throughput_rates(
                        pipeline_key,
                        device,
                        kind,
                        bytes_per_sec,
                        files_per_sec,
                        sample_files,
                        sample_bytes,
                        updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(pipeline_key, device, kind) DO UPDATE SET
                        bytes_per_sec = excluded.bytes_per_sec,
                        files_per_sec = excluded.files_per_sec,
                        sample_files = excluded.sample_files,
                        sample_bytes = excluded.sample_bytes,
                        updated_at = excluded.updated_at
                    """,
                    (
                        d.pipeline_key,
                        d.device,
                        d.kind,
                        new_bps,
                        new_fps,
                        total_files,
                        total_bytes,
                        now,
                    ),
                )
                merged_out.append(
                    ThroughputRate(
                        pipeline_key=d.pipeline_key,
                        device=d.device,
                        kind=d.kind,
                        bytes_per_sec=new_bps,
                        files_per_sec=new_fps,
                        sample_files=total_files,
                        sample_bytes=total_bytes,
                        updated_at=now,
                    )
                )
        return merged_out
