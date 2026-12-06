"""SQLite storage for indexed media vectors, ephemeral ad-hoc cache, and FTS5."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np

from media_index.audio import AUDIO_EXTENSIONS, VIDEO_EXTENSIONS
from media_index.documents import CODE_EXTENSIONS, DOCUMENT_EXTENSIONS, PDF_EXTENSIONS
from media_index.multivector import MultiVectorRecord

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


class RootSnapshot:
    """A root's indexed files (path and ``indexed_at``) and failure records ((path, layout) and
    ``failed_at``) at the moment it is taken, read a page at a time.

    In WAL mode it is one read transaction on a read-only connection of its own, so pages read
    later still show that moment while the store writes meanwhile. Without WAL, a read
    transaction held that long would block the store's writes, so it is read whole when taken.
    """

    def __init__(self, store: MediaIndexStore, root_path: str) -> None:
        self._conn: sqlite3.Connection | None = None
        conn = store._conn
        if store.wal:
            conn = self._conn = sqlite3.connect(
                store.db_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30.0
            )
            conn.isolation_level = None
            conn.row_factory = store._conn.row_factory
        try:
            if self._conn is not None:
                conn.execute("BEGIN")
            # The first statement starts the transaction: this is the moment it shows.
            files: Iterator[sqlite3.Row] = conn.execute(
                "SELECT path, indexed_at FROM files WHERE root_path = ?", (root_path,)
            )
            failures: Iterator[sqlite3.Row] = conn.execute(
                """
                SELECT path, layout_space_id, failed_at FROM file_failures WHERE root_path = ?
                """,
                (root_path,),
            )
            if self._conn is None:
                files, failures = iter(list(files)), iter(list(failures))
        except BaseException:
            self.close()
            raise
        self._files = files
        self._failures = failures

    def page(
        self, limit: int
    ) -> tuple[list[tuple[str, float]], list[tuple[tuple[str, str], float]]]:
        """The next ``limit`` files and failure records; both empty once all are read."""
        files = [(str(row["path"]), float(row["indexed_at"])) for row in islice(self._files, limit)]
        failures = [
            ((str(row["path"]), str(row["layout_space_id"])), float(row["failed_at"]))
            for row in islice(self._failures, limit)
        ]
        return files, failures

    def close(self) -> None:
        """End the read transaction."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> RootSnapshot:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class MediaIndexStore:
    """Single-file SQLite store with WAL mode, vectors, ephemeral cache, and FTS5."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(db_path),
            timeout=30.0,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA busy_timeout=30000")
        #: Whether the database is in WAL mode, where readers never block the writer.
        self.wal = self._enable_wal_with_retry()
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._init_schema()

    def _enable_wal_with_retry(self, timeout_s: float = 10.0) -> bool:
        """Enable WAL journal mode, retrying transient lock errors during concurrent startup.

        Returns whether it is on: SQLite keeps another mode where WAL is unavailable."""
        deadline = time.monotonic() + timeout_s
        delay = 0.005
        while True:
            try:
                row = self._conn.execute("PRAGMA journal_mode=WAL").fetchone()
                return str(row[0]).lower() == "wal"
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

    def _init_schema(self) -> None:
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
                        PRIMARY KEY (path, layout_space_id),
                        FOREIGN KEY (path) REFERENCES files(path) ON DELETE CASCADE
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
                self._conn.execute("CREATE INDEX IF NOT EXISTS idx_files_root ON files(root_path)")
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_files_name_cf ON files(filename_cf)"
                )
                self._conn.execute("CREATE INDEX IF NOT EXISTS idx_files_stem_cf ON files(stem_cf)")
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_vectors_space ON file_vectors(layout_space_id)"
                )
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
        with self._conn:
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
                    time.time(),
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
    ) -> bool:
        """Atomically validate and persist one file record, its layout vector, units, and FTS5.

        Acquires SQLite's ``BEGIN IMMEDIATE`` write lock before invoking
        ``validate_before_write`` so concurrent connections cannot interleave a
        snapshot check with a newer replacement write.
        """
        vec_f32 = np.asarray(vector, dtype=np.float32)
        blob = vec_f32.tobytes()
        now = time.time()
        p = Path(path)
        filename_cf = p.name.casefold()
        stem_cf = p.stem.casefold()
        prev_isolation = self._conn.isolation_level
        self._conn.isolation_level = None
        try:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if validate_before_write is not None and not validate_before_write():
                    self._conn.execute("ROLLBACK")
                    return False
                prev = self._conn.execute(
                    "SELECT size, mtime_ns, file_sha256 FROM files WHERE path = ?",
                    (path,),
                ).fetchone()
                file_changed = prev is not None and (
                    int(prev["size"]) != size
                    or int(prev["mtime_ns"]) != mtime_ns
                    or str(prev["file_sha256"]) != digest
                )
                if file_changed:
                    self._conn.execute(
                        "DELETE FROM file_vectors WHERE path = ? AND layout_space_id != ?",
                        (path, layout_space_id),
                    )
                    self._conn.execute("DELETE FROM units WHERE path = ?", (path,))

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
                        path,
                        root_path,
                        filename_cf,
                        stem_cf,
                        size,
                        mtime_ns,
                        digest,
                        kind,
                        width,
                        height,
                        now,
                    ),
                )
                self._conn.execute(
                    """
                    INSERT INTO file_vectors (
                        path, layout_space_id, source_size, source_mtime_ns,
                        source_sha256, dim, vector_blob, updated_at, pipeline_sig
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(path, layout_space_id) DO UPDATE SET
                        source_size = excluded.source_size,
                        source_mtime_ns = excluded.source_mtime_ns,
                        source_sha256 = excluded.source_sha256,
                        dim = excluded.dim,
                        vector_blob = excluded.vector_blob,
                        updated_at = excluded.updated_at,
                        pipeline_sig = excluded.pipeline_sig
                    """,
                    (
                        path,
                        layout_space_id,
                        size,
                        mtime_ns,
                        digest,
                        int(vec_f32.shape[0]),
                        blob,
                        now,
                        pipeline_sig,
                    ),
                )
                if pipeline_sig:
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
                            (path, layout_space_id, pipeline_sig),
                        ).fetchall()
                    ]
                    for other in stale:
                        self._conn.execute(
                            "DELETE FROM unit_vectors WHERE path = ? AND layout_space_id = ?",
                            (path, other),
                        )
                        self._conn.execute(
                            "DELETE FROM file_vectors WHERE path = ? AND layout_space_id = ?",
                            (path, other),
                        )
                self._conn.execute("DELETE FROM fts_files WHERE path = ?", (path,))
                self._conn.execute(
                    "INSERT INTO fts_files (path, filename, stem) VALUES (?, ?, ?)",
                    (path, p.name, p.stem),
                )
                if units:
                    self._conn.execute("DELETE FROM fts_units WHERE path = ?", (path,))
                    self._conn.execute(
                        "DELETE FROM unit_vectors WHERE path = ? AND layout_space_id = ?",
                        (path, layout_space_id),
                    )
                    # Replace units for this file when unit_ids differ from previous write.
                    new_unit_ids = {u.unit_id for u in units}
                    existing_unit_rows = self._conn.execute(
                        "SELECT unit_id FROM units WHERE path = ?", (path,)
                    ).fetchall()
                    for row in existing_unit_rows:
                        old_uid = str(row["unit_id"])
                        if old_uid not in new_unit_ids:
                            self._conn.execute("DELETE FROM units WHERE unit_id = ?", (old_uid,))

                    for unit in units:
                        box_json = json.dumps(list(unit.box)) if unit.box is not None else None
                        self._conn.execute(
                            """
                            INSERT INTO units (
                                unit_id, path, root_path, kind, unit_index,
                                page, box_json, start_sec, end_sec, char_start, char_end,
                                text, transcript, features_json, caption,
                                source_size, source_mtime_ns, source_sha256, updated_at
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                                updated_at = excluded.updated_at
                            """,
                            (
                                unit.unit_id,
                                path,
                                root_path,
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
                                size,
                                mtime_ns,
                                digest,
                                now,
                            ),
                        )
                        u_vec_blob: bytes | None = None
                        u_mv_blob: bytes | None = None
                        u_dim = int(vec_f32.shape[0])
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
                                path,
                                layout_space_id,
                                model_id,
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
                                path,
                                p.name,
                                unit.text,
                                unit.transcript,
                                unit.caption,
                            ),
                        )
                self._conn.execute(
                    "DELETE FROM file_failures WHERE path = ? AND layout_space_id = ?",
                    (path, layout_space_id),
                )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        finally:
            self._conn.isolation_level = prev_isolation
        return True

    def root_snapshot(self, root_path: str) -> RootSnapshot:
        """What is indexed or recorded as failed under ``root_path`` now, kept as it is now."""
        return RootSnapshot(self, root_path)

    def prune_unchanged(
        self,
        root_path: str,
        files: Sequence[tuple[str, float]],
        failures: Sequence[tuple[tuple[str, str], float]],
    ) -> int:
        """Forget ``files`` and ``failures`` under ``root_path``, each only while unchanged since
        its snapshot (``indexed_at``/``failed_at``). Returns the files forgotten."""
        pruned = 0
        with self._conn:
            for path, indexed_at in files:
                cur = self._conn.execute(
                    "DELETE FROM files WHERE path = ? AND root_path = ? AND indexed_at = ?",
                    (path, root_path, indexed_at),
                )
                if cur.rowcount:
                    self._conn.execute("DELETE FROM fts_units WHERE path = ?", (path,))
                    self._conn.execute("DELETE FROM fts_files WHERE path = ?", (path,))
                    pruned += 1
            for (path, layout), failed_at in failures:
                self._conn.execute(
                    """
                    DELETE FROM file_failures
                    WHERE root_path = ? AND path = ? AND layout_space_id = ? AND failed_at = ?
                    """,
                    (root_path, path, layout, failed_at),
                )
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

    def load_vectors(
        self,
        *,
        layout_space_id: str,
        roots: Sequence[str] | None = None,
        kinds: Sequence[str] | None = None,
    ) -> list[VectorRow]:
        """Load indexed layout vectors filtered by optional roots and kinds."""
        clauses = ["v.layout_space_id = ?"]
        params: list[object] = [layout_space_id]
        if roots:
            root_sql, root_params = _build_root_filter_sql(roots)
            clauses.append(root_sql)
            params.extend(root_params)
        if kinds:
            placeholders = ",".join("?" for _ in kinds)
            clauses.append(f"f.kind IN ({placeholders})")
            params.extend(kinds)

        sql = f"""
            SELECT f.path, f.root_path, f.kind, v.layout_space_id, v.dim, v.vector_blob
            FROM files f
            JOIN file_vectors v ON v.path = f.path
            WHERE {" AND ".join(clauses)}
            ORDER BY f.path
        """
        rows = self._conn.execute(sql, params).fetchall()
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

    def load_unit_vectors(
        self,
        *,
        layout_space_id: str,
        roots: Sequence[str] | None = None,
        kinds: Sequence[str] | None = None,
    ) -> list[UnitVectorRow]:
        """Load per-unit location metadata and single/multi-vector retrieval representations."""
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
            raw_box = row["box_json"]
            box: tuple[float, float, float, float] | None = None
            if raw_box:
                parsed = json.loads(raw_box)
                if isinstance(parsed, list) and len(parsed) == 4:
                    box = (
                        float(parsed[0]),
                        float(parsed[1]),
                        float(parsed[2]),
                        float(parsed[3]),
                    )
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
                raw_box = row["box_json"]
                box: tuple[float, float, float, float] | None = None
                if raw_box:
                    parsed = json.loads(raw_box)
                    if isinstance(parsed, list) and len(parsed) == 4:
                        box = (
                            float(parsed[0]),
                            float(parsed[1]),
                            float(parsed[2]),
                            float(parsed[3]),
                        )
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
        digest_list = list(dict.fromkeys(digests))
        if not digest_list:
            return {}
        placeholders = ",".join("?" for _ in digest_list)
        rows = self._conn.execute(
            f"""
            SELECT file_sha256, vector_blob
            FROM ephemeral_vectors
            WHERE layout_space_id = ? AND file_sha256 IN ({placeholders})
            """,
            [layout_space_id, *digest_list],
        ).fetchall()
        return {
            str(row["file_sha256"]): np.frombuffer(row["vector_blob"], dtype=np.float32).copy()
            for row in rows
        }

    def put_ephemeral_vector(
        self,
        *,
        digest: str,
        layout_space_id: str,
        vector: np.ndarray,
    ) -> None:
        """Persist an ephemeral ad-hoc embedding without polluting indexed folders."""
        vec_f32 = np.asarray(vector, dtype=np.float32)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO ephemeral_vectors (
                    file_sha256, layout_space_id, dim, vector_blob, created_at
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(file_sha256, layout_space_id) DO UPDATE SET
                    dim = excluded.dim,
                    vector_blob = excluded.vector_blob,
                    created_at = excluded.created_at
                """,
                (digest, layout_space_id, int(vec_f32.shape[0]), vec_f32.tobytes(), time.time()),
            )
