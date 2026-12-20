"""``load_vectors`` returns its rows by (path, space) without sorting vector blobs in SQL (#97)."""

from __future__ import annotations

import contextlib
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from media_index.store import MediaIndexStore, VectorRow

SPACE = "m:single_vector:v1:mean"
OTHER_SPACE = "m2:single_vector:v1:mean"
DIM = 2048  # 8 KB blobs overflow a 4 KB page, as real vectors do
# Inserted in this order, which neither code point nor casefold order matches.
NAMES = [
    "é.png",
    "Z/x.png",
    "a.png",
    "B.png",
    "😀.png",
    "\uff21.png",
    "\U0001d538.png",
    "E.png",
    "z.png",
]


@pytest.fixture
def store(tmp_path: Path) -> Iterator[MediaIndexStore]:
    db = tmp_path / "index.db"
    MediaIndexStore(db).close()
    root, other = tmp_path / "root", tmp_path / "other"
    with contextlib.closing(sqlite3.connect(db)) as conn, conn:
        for i, name in enumerate([*NAMES, "other/a.png"]):
            path = other / "a.png" if name == "other/a.png" else root / name
            kind = "video" if name.endswith("x.png") else "image"
            conn.execute(
                "INSERT INTO files(path, root_path, size, mtime_ns, file_sha256, kind, indexed_at)"
                " VALUES (?, ?, 1, 1, 'sha', ?, 1.0)",
                (str(path), str(path.parent), kind),
            )
            # Every other file also has a vector in the second space.
            spaces = [OTHER_SPACE, SPACE] if i % 2 else [SPACE]
            for space in spaces:
                conn.execute(
                    """
                    INSERT INTO file_vectors(path, layout_space_id, source_size, source_mtime_ns,
                        source_sha256, dim, vector_blob, updated_at, decode_fallback,
                        unit_count, model_id)
                    VALUES (?, ?, 1, 1, ?, ?, ?, ?, ?, 1, ?)
                    """,
                    (
                        str(path),
                        space,
                        f"sha-{i}",
                        DIM,
                        np.full(DIM, i + 1, dtype=np.float32).tobytes(),
                        float(10 + i),
                        int(name == "B.png"),
                        space.split(":")[0],
                    ),
                )
    opened = MediaIndexStore(db)
    # SQLite would otherwise return one path's spaces in order by chance, leaving the
    # second sort key untested.
    opened._conn.execute("PRAGMA reverse_unordered_selects=ON")
    yield opened
    opened.close()


def _fields(rows: list[VectorRow]) -> list[tuple[object, ...]]:
    return [
        (
            r.path,
            r.root_path,
            r.kind,
            r.layout_space_id,
            r.vector.tobytes(),
            r.updated_at,
            r.source_sha256,
            r.unit_count,
        )
        for r in rows
    ]


def _main_load_vectors(
    store: MediaIndexStore,
    layout_space_id: str | list[str],
    paths: list[str] | None = None,
    roots: list[str] | None = None,
    kinds: list[str] | None = None,
    since_updated_at: float | None = None,
    strict_embedding: bool = False,
) -> list[VectorRow]:
    """``load_vectors`` as main ran it (13ed6e9): its SQL with ``ORDER BY`` in SQL."""
    clauses, params = store._layout_filters(layout_space_id, paths, roots)
    if strict_embedding:
        clauses.append("v.decode_fallback = 0")
    if kinds:
        clauses.append(f"f.kind IN ({','.join('?' for _ in kinds)})")
        params.extend(kinds)
    if since_updated_at is not None:
        clauses.append("v.updated_at > ?")
        params.append(float(since_updated_at))
    rows = store._conn.execute(
        f"""
        SELECT f.path, f.root_path, f.kind, v.layout_space_id, v.dim, v.vector_blob,
            v.updated_at, v.source_sha256, v.unit_count
        FROM files f
        JOIN file_vectors v ON v.path = f.path
        WHERE {" AND ".join(clauses)}
        ORDER BY f.path,v.layout_space_id
        """,
        params,
    ).fetchall()
    return [
        VectorRow(
            path=str(r["path"]),
            root_path=str(r["root_path"]),
            kind=str(r["kind"]),
            layout_space_id=str(r["layout_space_id"]),
            vector=np.frombuffer(r["vector_blob"], dtype=np.float32).copy(),
            updated_at=float(r["updated_at"]),
            source_sha256=str(r["source_sha256"]),
            unit_count=max(1, int(r["unit_count"])),
        )
        for r in rows
    ]


CALLS = [
    pytest.param({"layout_space_id": SPACE}, id="one_space"),
    pytest.param({"layout_space_id": [OTHER_SPACE, SPACE, "unstored:v1"]}, id="spaces"),
    pytest.param({"layout_space_id": SPACE, "roots": ["root"]}, id="root"),
    pytest.param({"layout_space_id": SPACE, "roots": ["root", "other"]}, id="roots"),
    pytest.param({"layout_space_id": [SPACE, OTHER_SPACE], "kinds": ["image"]}, id="kinds"),
    pytest.param({"layout_space_id": SPACE, "since_updated_at": 13.0}, id="since_boundary"),
    pytest.param({"layout_space_id": SPACE, "since_updated_at": 13.5}, id="since"),
    pytest.param({"layout_space_id": [SPACE, OTHER_SPACE], "strict_embedding": True}, id="strict"),
    pytest.param({"layout_space_id": [SPACE, OTHER_SPACE], "paths": "some"}, id="paths"),
]


def _resolve(kwargs: dict[str, object], tmp_path: Path) -> dict[str, object]:
    out = dict(kwargs)
    if "roots" in out:
        out["roots"] = [str(tmp_path / r) for r in out["roots"]]  # type: ignore[attr-defined]
    if out.get("paths") == "some":  # unsorted, with a repeat and a path never indexed
        names = [NAMES[4], NAMES[0], NAMES[2], NAMES[0], "missing.png"]
        out["paths"] = [str(tmp_path / "root" / n) for n in names]
    return out


@pytest.mark.parametrize("kwargs", CALLS)
def test_rows_match_main_in_order(
    store: MediaIndexStore, tmp_path: Path, kwargs: dict[str, object]
) -> None:
    """Rows, their fields and their order are what main's ``ORDER BY f.path,
    v.layout_space_id`` gave: Python orders ``str`` by code point, as SQLite's BINARY
    collation orders UTF-8."""
    call = _resolve(kwargs, tmp_path)
    expected = _main_load_vectors(store, **call)  # type: ignore[arg-type]
    assert len(expected) >= 2  # every call selects something to order
    assert _fields(store.load_vectors(**call)) == _fields(expected)  # type: ignore[arg-type]


@pytest.mark.parametrize("kwargs", CALLS[:2])
def test_load_vectors_sorts_no_vector_blob_in_sql(
    store: MediaIndexStore, tmp_path: Path, kwargs: dict[str, object]
) -> None:
    """#97: an SQL ``ORDER BY`` here copies every selected vector blob into a temporary
    B-tree before the first row comes back."""
    statements: list[str] = []
    store._conn.set_trace_callback(statements.append)
    try:
        assert store.load_vectors(**_resolve(kwargs, tmp_path))  # type: ignore[arg-type]
    finally:
        store._conn.set_trace_callback(None)
    reads = [s for s in statements if "vector_blob" in s]
    assert len(reads) == 1
    assert "ORDER BY" not in reads[0].upper()
