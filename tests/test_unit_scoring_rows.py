"""``load_unit_scoring_rows`` returns what ``load_unit_vectors`` does, minus the text (#92)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pytest

from media_index.store import MediaIndexStore, UnitScoringRow, UnitVectorRow

SPACE = "m:multi_vector_int8:v1:mean"
OTHER_SPACE = "m2:single_vector:v1:mean"


def _insert_unit(
    conn: sqlite3.Connection,
    path: Path,
    index: int,
    *,
    kind: str = "image",
    space: str = SPACE,
    dim: int = 4,
    vector: bool = False,
    multi: bool = True,
    box: list[float] | None = None,
    page: int | None = None,
    times: tuple[float, float] | None = None,
    unit_row: bool = True,
) -> None:
    unit_id = f"{path}#{index}"
    if unit_row:
        conn.execute(
            """
            INSERT INTO units(unit_id, path, root_path, kind, unit_index, page, box_json,
                start_sec, end_sec, text, source_size, source_mtime_ns, source_sha256,
                updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 'sha', 1.0)
            """,
            (
                unit_id,
                str(path),
                str(path.parent),
                kind,
                index,
                page,
                json.dumps(box) if box is not None else None,
                times[0] if times else None,
                times[1] if times else None,
                f"text of {unit_id} " * 50,
            ),
        )
    rng = np.random.default_rng(
        int(hashlib.sha256(f"{unit_id}|{space}".encode()).hexdigest()[:8], 16)
    )
    conn.execute(
        """
        INSERT INTO unit_vectors(unit_id, path, layout_space_id, model_id, representation, dim,
            vector_blob, multi_vector_blob, updated_at)
        VALUES (?, ?, ?, 'm', 'r', ?, ?, ?, 1.0)
        """,
        (
            unit_id,
            str(path),
            space,
            dim,
            rng.standard_normal(dim).astype(np.float32).tobytes() if vector else None,
            rng.integers(0, 256, 3 * dim, dtype=np.uint8).tobytes() if multi else None,
        ),
    )


def _insert_file(conn: sqlite3.Connection, path: Path, kind: str = "image") -> None:
    conn.execute(
        """
        INSERT INTO files(path, root_path, size, mtime_ns, file_sha256, kind, indexed_at)
        VALUES (?, ?, 1, 1, 'sha', ?, 1.0)
        """,
        (str(path), str(path.parent), kind),
    )


@pytest.fixture
def store(tmp_path: Path) -> Iterator[MediaIndexStore]:
    db = tmp_path / "index.db"
    MediaIndexStore(db).close()
    root, other = tmp_path / "root", tmp_path / "other"
    # Inserted in reverse of the order they are read back, so neither the table's rowid
    # order nor an index's matches it by chance. Code point order differs from casefold
    # order here: "E" < "z" < "é" < "Ω" < "😀".
    names = ["😀.png", "Ω.png", "é.png", "z.png", "E.png"]
    # Foreign keys are off on this connection, so a unit can outlive its file row.
    with contextlib.closing(sqlite3.connect(db)) as conn, conn:
        doc = root / "doc.pdf"
        _insert_file(conn, doc, "pdf")
        for index in (2, 0, 1):  # out of order
            _insert_unit(
                conn,
                doc,
                index,
                kind="pdf",
                page=index + 1,
                box=[0.1 * index, 0.2, 0.3, 0.4] if index != 1 else None,
                vector=index == 0,
                multi=index != 0,
            )
        _insert_unit(conn, doc, 2, space=OTHER_SPACE, vector=True, multi=False, unit_row=False)
        clip = root / "clip.mp4"
        _insert_file(conn, clip, "video")
        _insert_unit(conn, clip, 1, kind="video", times=(2.0, 4.0), dim=8)  # mixed dim
        _insert_unit(conn, clip, 0, kind="video", times=(0.0, 2.0))
        for name in names:
            path = root / name
            _insert_file(conn, path)
            _insert_unit(conn, path, 0)
            _insert_unit(conn, path, 0, space=OTHER_SPACE, vector=True, multi=False, unit_row=False)
        bare = root / "bare.png"
        _insert_file(conn, bare)
        _insert_unit(conn, bare, 0, multi=False)  # neither blob
        _insert_unit(conn, root / "ghost.png", 0)  # no file row
        outside = other / "a.png"
        _insert_file(conn, outside)
        _insert_unit(conn, outside, 0)
        _insert_unit(conn, outside, 0, space=OTHER_SPACE, vector=True, unit_row=False)
    opened = MediaIndexStore(db)
    yield opened
    opened.close()


def _fields(rows: Sequence[UnitVectorRow | UnitScoringRow]) -> list[tuple[object, ...]]:
    return [
        (
            r.unit_id,
            r.path,
            r.kind,
            r.page,
            r.box,
            r.start_sec,
            r.end_sec,
            r.dim,
            None if r.vector is None else r.vector.tobytes(),
            r.multi_vector_blob,
        )
        for r in rows
    ]


@pytest.mark.parametrize("space", [SPACE, OTHER_SPACE])
@pytest.mark.parametrize(
    ("root", "kinds"),
    [
        pytest.param(None, None, id="all"),
        pytest.param("root", None, id="root"),
        pytest.param(None, ["pdf", "video"], id="kinds"),
        pytest.param("root", ["pdf", "video"], id="root_and_kinds"),
        pytest.param("other", None, id="outside"),
    ],
)
def test_scoring_rows_match_unit_vectors_in_order(
    store: MediaIndexStore, tmp_path: Path, space: str, root: str | None, kinds: list[str] | None
) -> None:
    roots = None if root is None else [str(tmp_path / root)]
    full = store.load_unit_vectors(layout_space_id=space, roots=roots, kinds=kinds)
    lean = store.load_unit_scoring_rows(layout_space_id=space, roots=roots, kinds=kinds)
    assert full  # every scope selects something
    assert _fields(lean) == _fields(full)


def test_scoring_rows_cover_every_kind_of_unit(store: MediaIndexStore, tmp_path: Path) -> None:
    """The fixture holds what the comparison must cover, in code point order of path."""
    rows = store.load_unit_scoring_rows(layout_space_id=SPACE)
    root = tmp_path / "root"
    assert [r.path for r in rows] == sorted(r.path for r in rows)
    assert [r.unit_id for r in rows if r.path == str(root / "doc.pdf")] == [
        f"{root / 'doc.pdf'}#{i}" for i in range(3)
    ]
    assert [Path(r.path).name for r in rows if Path(r.path).stem in {"😀", "Ω", "é", "z", "E"}] == [
        "E.png",
        "z.png",
        "é.png",
        "Ω.png",
        "😀.png",
    ]
    assert any(r.vector is not None and r.multi_vector_blob is None for r in rows)
    assert any(r.vector is None and r.multi_vector_blob is None for r in rows)
    assert {r.dim for r in rows} == {4, 8}
    assert str(root / "ghost.png") not in {r.path for r in rows}  # no file row
    assert any(r.box is not None for r in rows)
