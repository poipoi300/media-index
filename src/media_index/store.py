"""SQLite storage for indexed media vectors, ephemeral ad-hoc cache, and FTS5."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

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


@dataclass(frozen=True, slots=True)
class FailedFileMeta:
    """Per-layout failure record for unreadable or undecodable files."""

    path: str
    root_path: str
    size: int
    mtime_ns: int
    layout_space_id: str
    error: str


@dataclass(frozen=True, slots=True)
class VectorRow:
    """One stored file vector row."""

    path: str
    root_path: str
    kind: str
    layout_space_id: str
    vector: np.ndarray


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
        self._enable_wal_with_retry()
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._init_schema()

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
                self._migrate_files_casefold_columns()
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
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        finally:
            self._conn.isolation_level = prev_isolation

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

    def upsert_folder(self, root_path: str, excludes: Sequence[str] = ()) -> None:
        """Register or update an indexed folder root."""
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO folders (root_path, excludes_json, added_at)
                VALUES (?, ?, ?)
                ON CONFLICT(root_path) DO UPDATE SET
                    excludes_json = excluded.excludes_json
                """,
                (root_path, json.dumps(list(excludes)), time.time()),
            )

    def list_folders(self) -> list[tuple[str, list[str]]]:
        """Return all registered folder roots and their excluded subpaths."""
        rows = self._conn.execute(
            "SELECT root_path, excludes_json FROM folders ORDER BY root_path"
        ).fetchall()
        return [(str(row["root_path"]), list(json.loads(row["excludes_json"]))) for row in rows]

    def get_file_meta(self, path: str, layout_space_id: str) -> IndexedFileMeta | None:
        """Fetch per-layout incremental-indexing metadata for a path."""
        row = self._conn.execute(
            """
            SELECT path, source_size, source_mtime_ns, source_sha256, layout_space_id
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
        )

    def get_file_failure(self, path: str, layout_space_id: str) -> FailedFileMeta | None:
        """Fetch a recorded indexing failure for a path and layout space."""
        row = self._conn.execute(
            """
            SELECT path, root_path, source_size, source_mtime_ns, layout_space_id, error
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
    ) -> None:
        """Persist a per-snapshot indexing failure so incremental batches advance past it."""
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO file_failures (
                    path, root_path, layout_space_id, source_size, source_mtime_ns,
                    error, failed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(path, layout_space_id) DO UPDATE SET
                    root_path = excluded.root_path,
                    source_size = excluded.source_size,
                    source_mtime_ns = excluded.source_mtime_ns,
                    error = excluded.error,
                    failed_at = excluded.failed_at
                """,
                (path, root_path, layout_space_id, size, mtime_ns, error, time.time()),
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
        validate_before_write: Callable[[], bool] | None = None,
    ) -> bool:
        """Atomically validate and persist one file record, its layout vector, and its FTS5 row.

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
                if prev is not None and (
                    int(prev["size"]) != size
                    or int(prev["mtime_ns"]) != mtime_ns
                    or str(prev["file_sha256"]) != digest
                ):
                    self._conn.execute(
                        "DELETE FROM file_vectors WHERE path = ? AND layout_space_id != ?",
                        (path, layout_space_id),
                    )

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
                        source_sha256, dim, vector_blob, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(path, layout_space_id) DO UPDATE SET
                        source_size = excluded.source_size,
                        source_mtime_ns = excluded.source_mtime_ns,
                        source_sha256 = excluded.source_sha256,
                        dim = excluded.dim,
                        vector_blob = excluded.vector_blob,
                        updated_at = excluded.updated_at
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
                    ),
                )
                self._conn.execute("DELETE FROM fts_files WHERE path = ?", (path,))
                self._conn.execute(
                    "INSERT INTO fts_files (path, filename, stem) VALUES (?, ?, ?)",
                    (path, p.name, p.stem),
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

    def prune_missing_under_root(self, root_path: str, live_paths: set[str]) -> int:
        """Delete files and stale failure records under root_path no longer on disk."""
        rows = self._conn.execute(
            "SELECT path FROM files WHERE root_path = ?", (root_path,)
        ).fetchall()
        stale = [str(row["path"]) for row in rows if str(row["path"]) not in live_paths]
        fail_rows = self._conn.execute(
            "SELECT DISTINCT path FROM file_failures WHERE root_path = ?", (root_path,)
        ).fetchall()
        stale_failures = [
            str(row["path"]) for row in fail_rows if str(row["path"]) not in live_paths
        ]
        if not stale and not stale_failures:
            return 0
        with self._conn:
            for path in stale:
                self._conn.execute("DELETE FROM fts_files WHERE path = ?", (path,))
                self._conn.execute("DELETE FROM files WHERE path = ?", (path,))
            for path in stale_failures:
                self._conn.execute(
                    "DELETE FROM file_failures WHERE root_path = ? AND path = ?",
                    (root_path, path),
                )
        return len(stale)

    def count_indexed_files(self) -> int:
        """Count permanently indexed files."""
        row = self._conn.execute("SELECT COUNT(*) AS n FROM files").fetchone()
        return int(row["n"]) if row is not None else 0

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
