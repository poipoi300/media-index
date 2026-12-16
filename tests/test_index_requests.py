"""Daemon-owned index requests: ``index_folders`` with ``wait: false``, followed by id in
``status``, with consent asked before indexing the home folder, ``/``, a network share, or a lot."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import tempfile
import threading
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from media_index import indexer as indexer_module
from media_index.backend import StubImageBackend
from media_index.client import AsyncMediaIndexClient, MediaIndexClient
from media_index.gpu_manager import GpuResourceManager
from media_index.indexer import MediaIndexer
from media_index.protocol import ProtocolError
from media_index.server import MediaIndexServer
from media_index.store import MediaIndexStore

#: Consent asked for nothing but itself: far above any test folder's size.
_LOTS = 10**15


def _indexer(store: MediaIndexStore) -> MediaIndexer:
    backend = StubImageBackend(dim=32, peak_vram_mib=0, simulate_gpu=False)
    manager = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: backend.gpu_resident,
        supports_gpu=False,
    )
    return MediaIndexer(store=store, backend=backend, gpu=manager)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[MediaIndexStore]:
    store = MediaIndexStore(tmp_path / "index.db")
    yield store
    store.close()


@pytest.fixture
def local_mounts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every folder lies on a local filesystem, whatever the machine running the tests has."""
    monkeypatch.setattr(indexer_module, "_read_mountinfo", lambda: _mountinfo(("/", "ext4")))


def _notes(root: Path, words: list[int]) -> list[Path]:
    root.mkdir(parents=True)
    paths = []
    for i, count in enumerate(words):
        path = root / f"note{i}.md"
        path.write_text(f"# Note {i}\n\n" + "lorem " * count, encoding="utf-8")
        paths.append(path)
    return paths


def _mountinfo(*mounts: tuple[str, str]) -> str:
    """A ``/proc/self/mountinfo`` listing ``(mount point, fstype)``, mounted in this order: each
    on the mount that was at its mount point then (the last of the deepest around it), and the
    first on one outside the listing. Paths are escaped as the kernel escapes them."""
    lines = []
    placed: list[tuple[int, Path]] = []
    for n, (point, fstype) in enumerate(mounts, start=20):
        around = [(len(mp.parts), i, mid) for i, (mid, mp) in enumerate(placed)]
        around = [entry for entry in around if Path(point).is_relative_to(placed[entry[1]][1])]
        parent = max(around)[2] if around else 1
        placed.append((n, Path(point)))
        escaped = "".join(f"\\{ord(c):03o}" if c in " \t\n\\" else c for c in point)
        lines.append(f"{n} {parent} 0:{n} / {escaped} rw,relatime shared:{n} - {fstype} src rw\n")
    return "".join(lines)


class _HeldWalk:
    """Holds each walk of a folder after it walks, until ``release``; ``then`` runs after."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.walked = threading.Event()
        self.release = threading.Event()
        self.then: Callable[[], None] = lambda: None
        self.calls = 0
        #: The last walk's arguments: its folder and the descriptor it reads through.
        self.args: tuple[Any, ...] = ()
        real = indexer_module._discover_files_anchored

        def held(*args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            self.args = args
            found = real(*args, **kwargs)
            self.walked.set()
            # A safety net only: every test releases the walk itself.
            self.release.wait(5)
            self.then()
            return found

        monkeypatch.setattr(indexer_module, "_discover_files_anchored", held)

    async def walking(self) -> None:
        await _until(self.walked.is_set)


async def _until(cond: Callable[[], bool]) -> None:
    for _ in range(500):
        if cond():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("never happened")


async def _settled(indexer: MediaIndexer) -> None:
    """Wait for every background request's task to end."""
    while indexer._background:
        await asyncio.gather(*indexer._background)


async def _requests(indexer: MediaIndexer) -> dict[int, dict[str, Any]]:
    return {req["request"]: req for req in (await indexer.status())["indexing"]["requests"]}


async def _consistent(indexer: MediaIndexer) -> dict[str, Any]:
    """``status`` indexing, checked: ``runs`` and ``queued`` are ``requests`` seen another way."""
    indexing: dict[str, Any] = (await indexer.status())["indexing"]
    requests = indexing["requests"]
    assert [req["request"] for req in requests] == sorted(req["request"] for req in requests)
    active = [req for req in requests if req["state"] in ("waiting", "running")]
    assert indexing["runs"] == [
        {key: value for key, value in req.items() if key != "error"} | {"state": "running"}
        for req in active
    ]
    assert indexing["queued"] == [req["roots"] for req in requests if req["state"] == "paused"]
    return indexing


async def test_a_background_request_replies_at_once_and_runs_to_done(
    store: MediaIndexStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "notes"
    paths = _notes(root, [10, 200])
    indexer = _indexer(store)
    held = _HeldWalk(monkeypatch)
    try:
        # The reply comes while the request cannot have walked yet, let alone indexed.
        reply = await indexer.index_folders([str(root)], wait=False)
        assert reply == {
            "request": 1,
            "instance": indexer.instance,
            "state": "waiting",
            "roots": [str(root.resolve())],
            "joined": False,
        }
        await held.walking()
        running = (await _requests(indexer))[1]
        assert (running["state"], running["scanning"], running["total_files"]) == (
            "running",
            True,
            0,
        )
        await _consistent(indexer)
        held.release.set()
        await _settled(indexer)
        done = (await _requests(indexer))[1]
        size = sum(path.stat().st_size for path in paths)
        assert done == {
            "request": 1,
            "roots": [str(root.resolve())],
            "state": "done",
            "scanning": False,
            "total_files": 2,
            "total_bytes": size,
            "done_files": 2,
            "done_bytes": size,
            "eta_seconds": 0.0,
            "by_kind": {
                "document": {
                    "total_files": 2,
                    "done_files": 2,
                    "total_bytes": size,
                    "done_bytes": size,
                    "bytes_per_sec": done["by_kind"]["document"]["bytes_per_sec"],
                    "files_per_sec": done["by_kind"]["document"]["files_per_sec"],
                }
            },
            "error": None,
        }
        indexing = await _consistent(indexer)
        assert (indexing["state"], indexing["runs"], indexing["indexed_files"]) == ("idle", [], 2)
    finally:
        held.release.set()


async def test_identical_requests_join_and_others_do_not(
    store: MediaIndexStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, other = tmp_path / "notes", tmp_path / "other"
    _notes(root, [10])
    _notes(other, [10])
    alias = tmp_path / "alias"
    alias.symlink_to(root)
    indexer = _indexer(store)
    held = _HeldWalk(monkeypatch)
    try:
        first = await indexer.index_folders([str(root), str(other)], wait=False)
        await held.walking()
        # The same folders, as a set and through a link, join the running request.
        joined = await indexer.index_folders([str(other), str(alias)], wait=False)
        assert joined == {
            "request": first["request"],
            "instance": indexer.instance,
            "state": "running",
            "roots": first["roots"],
            "joined": True,
        }
        # Any other field differing makes a new request; omitted ``excludes`` is not ``[]``.
        variants: list[dict[str, Any]] = [
            {"excludes": []},
            {"excludes": ["sub"]},
            {"include_code": False},
            {"steps": 1},
            {"batch_size": 8},
            {"device": "cpu"},
        ]
        made = [
            await indexer.index_folders([str(root), str(other)], wait=False, **kwargs)
            for kwargs in variants
        ]
        assert [reply["joined"] for reply in made] == [False] * len(variants)
        assert len({reply["request"] for reply in made} | {first["request"]}) == 7
        # A waiting request is joined too.
        again = await indexer.index_folders([str(root), str(other)], wait=False, excludes=[])
        assert (again["request"], again["state"], again["joined"]) == (
            made[0]["request"],
            "waiting",
            True,
        )
        assert len(await _requests(indexer)) == 7
        held.release.set()
        await _settled(indexer)
        # The joined id is followed through to its end.
        assert (await _requests(indexer))[joined["request"]]["state"] == "done"
        assert {req["state"] for req in (await _requests(indexer)).values()} == {"done"}
        # An ended request is not joined: the same request now starts anew.
        fresh = await indexer.index_folders([str(root), str(other)], wait=False)
        assert (fresh["request"], fresh["joined"]) == (8, False)
        await _settled(indexer)
    finally:
        held.release.set()


async def test_a_wait_true_request_can_be_joined(store: MediaIndexStore, tmp_path: Path) -> None:
    root = tmp_path / "notes"
    _notes(root, [10])
    indexer = _indexer(store)
    indexer.pause()
    queued = await indexer.index_folders([str(root)])
    assert queued["state"] == "paused"
    joined = await indexer.index_folders([str(root)], wait=False)
    assert (joined["request"], joined["state"], joined["joined"]) == (1, "paused", True)
    await indexer.resume()
    assert (await _requests(indexer))[1]["state"] == "done"


@pytest.mark.usefixtures("local_mounts")
async def test_a_request_started_while_another_was_estimated_is_joined(
    store: MediaIndexStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "notes"
    _notes(root, [10])
    indexer = _indexer(store)
    real = indexer._estimate
    gate = asyncio.Event()
    estimating: list[bool] = []

    async def gated(*args: Any, **kwargs: Any) -> dict[str, Any]:
        estimating.append(True)
        await gate.wait()
        return await real(*args, **kwargs)

    monkeypatch.setattr(indexer, "_estimate", gated)
    asks = [
        asyncio.ensure_future(
            indexer.index_folders([str(root)], wait=False, confirm_above_bytes=_LOTS)
        )
        for _ in range(2)
    ]
    await _until(lambda: len(estimating) == 2)
    gate.set()
    replies = [await ask for ask in asks]
    assert sorted(reply["joined"] for reply in replies) == [False, True]
    assert {reply["request"] for reply in replies} == {1}
    assert all(reply["pending_files"] == 1 for reply in replies)
    instance = (await indexer.status())["indexing"]["instance"]
    assert [reply["instance"] for reply in replies] == [instance] * 2
    await _settled(indexer)
    assert list(await _requests(indexer)) == [1]


@pytest.mark.usefixtures("local_mounts")
async def test_consent_is_asked_for_the_home_folder_and_nothing_starts(
    store: MediaIndexStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    _notes(home, [10])
    link = tmp_path / "link"
    link.symlink_to(home)
    monkeypatch.setenv("HOME", str(link))
    indexer = _indexer(store)
    for asked in (str(home), "~", str(link)):
        reply = await indexer.index_folders([asked], wait=False, confirm_above_bytes=_LOTS)
        assert reply == {
            "state": "needs_consent",
            "why": ["home"],
            "roots": [str(home.resolve())],
            "pending_files": 1,
            "pending_bytes": (home / "note0.md").stat().st_size,
        }
    indexing = await _consistent(indexer)
    assert (indexing["requests"], indexing["runs"], indexing["queued"]) == ([], [], [])
    assert store.get_folder_config(str(home.resolve())) is None
    # A folder inside home is not home.
    inside = home / "inside"
    _notes(inside, [10])
    reply = await indexer.index_folders([str(inside)], wait=False, confirm_above_bytes=_LOTS)
    assert (reply["request"], reply["state"], reply["pending_files"]) == (1, "waiting", 1)
    await _settled(indexer)


@pytest.mark.usefixtures("local_mounts")
async def test_consent_is_asked_for_the_filesystem_root(
    store: MediaIndexStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    walked: list[Path] = []

    def walk_nothing(root: Path, *args: Any, **kwargs: Any) -> tuple[list[Any], bool]:
        walked.append(root)
        return [], True

    monkeypatch.setattr(indexer_module, "_discover_with_stats", walk_nothing)
    indexer = _indexer(store)
    reply = await indexer.index_folders(["/"], wait=False, confirm_above_bytes=_LOTS)
    assert (reply["state"], reply["why"], reply["roots"]) == ("needs_consent", ["root"], ["/"])
    # The estimate walked it, as ``estimate`` does; nothing else did.
    assert walked == [Path("/")]
    assert (await indexer.status())["indexing"]["requests"] == []


async def test_consent_is_asked_for_a_network_share(
    store: MediaIndexStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folders = {
        name: tmp_path / name
        for name in ("nfs", "nfs/local", "my share", "fused", "sshfs", "plain")
    }
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    mounts = _mountinfo(
        ("/", "ext4"),
        (str(folders["nfs"]), "nfs4"),
        # Deeper, so it wins for what lies inside it.
        (str(folders["nfs/local"]), "ext4"),
        (str(folders["my share"]), "cifs"),
        # A FUSE subtype outside the documented set is local.
        (str(folders["fused"]), "fuse.mergerfs"),
        (str(folders["sshfs"]), "fuse.sshfs"),
    )
    monkeypatch.setattr(indexer_module, "_read_mountinfo", lambda: mounts)
    indexer = _indexer(store)

    async def why(name: str) -> list[str]:
        reply = await indexer.index_folders(
            [str(folders[name])], wait=False, confirm_above_bytes=_LOTS
        )
        return list(reply.get("why", []))

    assert await why("nfs") == ["network"]
    assert await why("my share") == ["network"]
    assert await why("sshfs") == ["network"]
    assert await why("nfs/local") == []
    assert await why("fused") == []
    assert await why("plain") == []
    await _settled(indexer)


def test_a_folders_filesystem_is_the_longest_mount_point_around_it() -> None:
    mounts = _mountinfo(
        ("/", "ext4"),
        ("/srv", "nfs"),
        ("/srv/data", "xfs"),
        ("/srv", "tmpfs"),
        ("/mnt/a b", "cifs"),
    )
    assert indexer_module._fstype_of(Path("/srv/x"), mounts) == "tmpfs"
    # The tmpfs mounted over /srv hides the xfs at /srv/data beneath it.
    assert indexer_module._fstype_of(Path("/srv/data/x"), mounts) == "tmpfs"
    assert indexer_module._fstype_of(Path("/srvx"), mounts) == "ext4"
    assert indexer_module._fstype_of(Path("/mnt/a b/c"), mounts) == "cifs"
    assert indexer_module._fstype_of(Path("/x"), "garbage\n") is None


@pytest.mark.usefixtures("local_mounts")
async def test_consent_is_asked_for_more_than_the_size_given(
    store: MediaIndexStore, tmp_path: Path
) -> None:
    root = tmp_path / "notes"
    paths = _notes(root, [10, 200])
    size = sum(path.stat().st_size for path in paths)
    indexer = _indexer(store)
    over = await indexer.index_folders([str(root)], wait=False, confirm_above_bytes=size - 1)
    assert over == {
        "state": "needs_consent",
        "why": ["size"],
        "roots": [str(root.resolve())],
        "pending_files": 2,
        "pending_bytes": size,
    }
    assert (await indexer.status())["indexing"]["requests"] == []
    at = await indexer.index_folders([str(root)], wait=False, confirm_above_bytes=size)
    assert (at["state"], at["pending_files"], at["pending_bytes"]) == ("waiting", 2, size)
    await _settled(indexer)
    # Only what is left to index counts.
    again = await indexer.index_folders([str(root)], wait=False, confirm_above_bytes=0)
    assert (again["state"], again["pending_bytes"]) == ("waiting", 0)
    await _settled(indexer)


@pytest.mark.usefixtures("local_mounts")
async def test_confirmed_roots_go_through_until_a_listed_path_resolves_elsewhere(
    store: MediaIndexStore, tmp_path: Path
) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    _notes(first, [10])
    _notes(second, [20])
    alias = tmp_path / "alias"
    alias.symlink_to(first)
    indexer = _indexer(store)
    asked = await indexer.index_folders([str(alias)], wait=False, confirm_above_bytes=0)
    assert (asked["state"], asked["roots"]) == ("needs_consent", [str(first.resolve())])
    # The link now names another folder: the consent given for the first does not cover it.
    alias.unlink()
    alias.symlink_to(second)
    moved = await indexer.index_folders(
        [str(alias)], wait=False, confirm_above_bytes=0, confirmed_roots=asked["roots"]
    )
    assert (moved["state"], moved["why"], moved["roots"]) == (
        "needs_consent",
        ["size"],
        [str(second.resolve())],
    )
    assert (await indexer.status())["indexing"]["requests"] == []
    started = await indexer.index_folders(
        [str(alias)], wait=False, confirm_above_bytes=0, confirmed_roots=moved["roots"]
    )
    assert (started["request"], started["state"], started["roots"]) == (
        1,
        "waiting",
        [str(second.resolve())],
    )
    assert started["pending_files"] == 1
    await _settled(indexer)
    assert (await _requests(indexer))[1]["state"] == "done"


@pytest.mark.usefixtures("local_mounts")
async def test_confirmed_roots_compare_as_a_set(store: MediaIndexStore, tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    _notes(a, [10])
    _notes(b, [10])
    indexer = _indexer(store)
    roots = [str(a), str(b)]
    assert (await indexer.index_folders(roots, wait=False, confirm_above_bytes=0))[
        "state"
    ] == "needs_consent"
    partial = await indexer.index_folders(
        roots, wait=False, confirm_above_bytes=0, confirmed_roots=[str(a)]
    )
    assert partial["state"] == "needs_consent"
    started = await indexer.index_folders(
        roots, wait=False, confirm_above_bytes=0, confirmed_roots=[str(b), str(a), str(a)]
    )
    assert (started["state"], started["joined"]) == ("waiting", False)
    await _settled(indexer)


async def test_a_request_moves_through_its_states(
    store: MediaIndexStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    _notes(a, [10, 20])
    _notes(b, [10])
    indexer = _indexer(store)
    held = _HeldWalk(monkeypatch)
    try:
        first = (await indexer.index_folders([str(a)], wait=False))["request"]
        second = (await indexer.index_folders([str(b)], wait=False))["request"]
        await held.walking()
        states = await _requests(indexer)
        assert (states[first]["state"], states[second]["state"]) == ("running", "waiting")
        await _consistent(indexer)
        # Paused during its walk: once walked, it queues with what it found, and so does the
        # one waiting behind it, without walking.
        indexer.pause()
        held.release.set()
        await _settled(indexer)
        assert held.calls == 1
        states = await _requests(indexer)
        assert [(s["state"], s["scanning"], s["total_files"]) for s in states.values()] == [
            ("paused", False, 2),
            ("paused", True, 0),
        ]
        indexing = await _consistent(indexer)
        assert indexing["queued"] == [[str(a.resolve())], [str(b.resolve())]]
        # Resumed, both keep their ids and run to their end.
        assert (await indexer.resume())["indexed"] == 3
        states = await _requests(indexer)
        assert [(i, s["state"], s["done_files"]) for i, s in states.items()] == [
            (first, "done", 2),
            (second, "done", 1),
        ]
        await _consistent(indexer)
    finally:
        held.release.set()


async def test_a_background_request_paused_mid_run_resumes_under_its_id(
    store: MediaIndexStore, tmp_path: Path
) -> None:
    root = tmp_path / "notes"
    _notes(root, [10, 20, 30])
    indexer = _indexer(store)
    paused: list[bool] = []

    async def between_files() -> None:
        [run] = (await indexer.status())["indexing"]["runs"]
        if run["done_files"] == 1 and not paused:
            paused.append(True)
            indexer.pause()

    indexer.set_control_barrier(between_files)
    reply = await indexer.index_folders([str(root)], wait=False, batch_size=1)
    await _settled(indexer)
    held = (await _requests(indexer))[reply["request"]]
    assert (held["state"], held["total_files"], held["done_files"]) == ("paused", 3, 1)
    indexing = await _consistent(indexer)
    assert (indexing["state"], indexing["queued"]) == ("paused", [[str(root.resolve())]])
    res = await indexer.resume()
    assert (res["state"], res["indexed"]) == ("idle", 2)
    requests = await _requests(indexer)
    assert list(requests) == [reply["request"]]
    done = requests[reply["request"]]
    # Resumed, it walked again and found what was left.
    assert (done["state"], done["total_files"], done["done_files"]) == ("done", 2, 2)


async def test_a_failing_background_request_ends_failed_and_the_next_one_runs(
    store: MediaIndexStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "notes"
    _notes(root, [10])
    indexer = _indexer(store)
    held = _HeldWalk(monkeypatch)

    def fail() -> None:
        held.then = lambda: None
        raise OSError("the disk went away")

    held.then = fail
    try:
        failing = await indexer.index_folders([str(root)], wait=False)
        await held.walking()
        waiting = await indexer.index_folders([str(root)], wait=False, excludes=[])
        assert (await _requests(indexer))[waiting["request"]]["state"] == "waiting"
        held.release.set()
        await _settled(indexer)
        requests = await _requests(indexer)
        assert (
            requests[failing["request"]]["state"],
            requests[failing["request"]]["error"],
        ) == ("failed", "the disk went away")
        assert (requests[waiting["request"]]["state"], requests[waiting["request"]]["error"]) == (
            "done",
            None,
        )
        assert requests[waiting["request"]]["done_files"] == 1
        assert held.calls == 2
        indexing = await _consistent(indexer)
        assert (indexing["state"], indexing["runs"]) == ("idle", [])
    finally:
        held.release.set()


async def test_a_cancelled_request_ends_failed_and_frees_its_turn(
    store: MediaIndexStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "notes"
    _notes(root, [10])
    indexer = _indexer(store)
    held = _HeldWalk(monkeypatch)
    try:
        first = asyncio.ensure_future(indexer.index_folders([str(root)]))
        await held.walking()
        cancelled = asyncio.ensure_future(indexer.index_folders([str(root)], excludes=[]))
        await _until(lambda: len(indexer._requests) == 2)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        ended = (await _requests(indexer))[2]
        assert (ended["state"], ended["error"]) == ("failed", "cancelled")
        held.release.set()
        await first
        assert (await _requests(indexer))[1]["state"] == "done"
    finally:
        held.release.set()


async def test_the_instance_is_fixed_for_the_indexers_life(
    store: MediaIndexStore, tmp_path: Path
) -> None:
    root = tmp_path / "notes"
    _notes(root, [10])
    indexer = _indexer(store)
    before = (await indexer.status())["indexing"]["instance"]
    await indexer.index_folders([str(root)], wait=False)
    await _settled(indexer)
    await indexer.index_folders([str(root)])
    after = (await indexer.status())["indexing"]["instance"]
    assert isinstance(before, str) and before and before == after
    # Another daemon (a restart) has another: the ids it hands out are another series.
    assert (await _indexer(store).status())["indexing"]["instance"] != before


async def test_ended_requests_are_forgotten_by_age_and_by_count(
    store: MediaIndexStore, tmp_path: Path
) -> None:
    missing = tmp_path / "missing"
    indexer = _indexer(store)
    now = [1000.0]
    indexer.clock = lambda: now[0]
    for _ in range(3):
        await indexer.index_folders([str(missing)])
        now[0] += 100
    assert list(await _requests(indexer)) == [1, 2, 3]
    # The first ended at 1000: at 1600 it is ten minutes old, then older.
    now[0] = 1600.0
    assert list(await _requests(indexer)) == [1, 2, 3]
    now[0] = 1600.5
    assert list(await _requests(indexer)) == [2, 3]
    # The 64 latest to end are kept, the oldest dropped first.
    for _ in range(70):
        await indexer.index_folders([str(missing)], wait=False)
        await _settled(indexer)
        now[0] += 1
    assert list(await _requests(indexer)) == list(range(10, 74))
    # An unfinished request outlives any number and age of ended ones.
    indexer.pause()
    await indexer.index_folders([str(missing)])
    requests = await _requests(indexer)
    assert (len(requests), requests[74]["state"]) == (65, "paused")
    now[0] += 10_000
    assert list(await _requests(indexer)) == [74]
    await indexer.resume()
    assert (await _requests(indexer))[74]["state"] == "done"


async def test_runs_and_queued_name_their_requests(
    store: MediaIndexStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    for folder in (a, b, c):
        _notes(folder, [10])
    indexer = _indexer(store)
    held = _HeldWalk(monkeypatch)
    try:
        first = await indexer.index_folders([str(a)], wait=False)
        await held.walking()
        second = asyncio.ensure_future(indexer.index_folders([str(b)]))
        await _until(lambda: len(indexer._requests) == 2)
        indexing = await _consistent(indexer)
        assert [(run["request"], run["scanning"]) for run in indexing["runs"]] == [
            (first["request"], True),
            (2, True),
        ]
        indexer.pause()
        third = await indexer.index_folders([str(c)], wait=False)
        held.release.set()
        await _settled(indexer)
        assert (await second)["state"] == "paused"
        indexing = await _consistent(indexer)
        assert indexing["runs"] == []
        assert indexing["queued"] == [[str(f.resolve())] for f in (a, b, c)]
        assert [r["request"] for r in indexing["requests"]] == [1, 2, third["request"]]
        await indexer.resume()
        indexing = await _consistent(indexer)
        assert {r["state"] for r in indexing["requests"]} == {"done"}
    finally:
        held.release.set()


async def test_the_socket_takes_wait_confirm_and_confirmed_roots(
    store: MediaIndexStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(indexer_module, "_read_mountinfo", lambda: _mountinfo(("/", "ext4")))
    root = tmp_path / "notes"
    _notes(root, [10])
    server = MediaIndexServer(_indexer(store), tmp_path / "unused.sock")
    resolved = str(root.resolve())
    base = {"cmd": "index_folders", "roots": [str(root)]}
    asked = await server.dispatch({**base, "wait": False, "confirm": {"above_bytes": 0}})
    assert (asked["state"], asked["why"]) == ("needs_consent", ["size"])
    started = await server.dispatch(
        {**base, "wait": False, "confirm": {"above_bytes": 0}, "confirmed_roots": [resolved]}
    )
    assert (started["request"], started["joined"]) == (1, False)
    await _settled(server.indexer)
    status = await server.dispatch({"cmd": "status"})
    assert status["indexing"]["requests"][0]["state"] == "done"
    for bad in (
        {"wait": "no"},
        {"wait": False, "confirm": 5},
        {"wait": False, "confirm": {}},
        {"wait": False, "confirm": {"above_bytes": -1}},
        {"wait": False, "confirm": {"above_bytes": True}},
        {"wait": False, "confirm": {"above_bytes": 0}, "confirmed_roots": "x"},
        # Consent belongs to requests that reply at once.
        {"confirm": {"above_bytes": 0}},
        {"wait": True, "confirmed_roots": [resolved]},
    ):
        with pytest.raises(ProtocolError) as refused:
            await server.dispatch({**base, **bad})
        assert refused.value.code == "invalid_request"
    # Today's request replies as it did, once indexing ends.
    res = await server.dispatch(base)
    assert (res["state"], res["indexed"]) == ("idle", 0)
    assert "request" not in res


@pytest.mark.usefixtures("local_mounts")
async def test_every_reply_naming_a_request_names_the_instance_status_reports(
    store: MediaIndexStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, other = tmp_path / "notes", tmp_path / "other"
    _notes(root, [10])
    _notes(other, [10])
    held = _HeldWalk(monkeypatch)

    async def ask(client: AsyncMediaIndexClient, folder: Path, **fields: Any) -> dict[str, Any]:
        return await client.request(
            {"cmd": "index_folders", "roots": [str(folder)], "wait": False, **fields}
        )

    async def instance(client: AsyncMediaIndexClient) -> str:
        indexing = (await client.request({"cmd": "status"}))["indexing"]
        return str(indexing["instance"])

    sock_base = os.environ.get("XDG_RUNTIME_DIR") or "/tmp"
    with tempfile.TemporaryDirectory(dir=sock_base, prefix="mi-") as sock_dir:
        sock = Path(sock_dir) / "s.sock"
        server = MediaIndexServer(_indexer(store), sock)
        await server.start()
        client = AsyncMediaIndexClient(sock)
        try:
            new = await ask(client, root)
            await held.walking()
            joined = await ask(client, root)
            consented = await ask(client, other, confirm={"above_bytes": _LOTS})
            consented_joined = await ask(client, other, confirm={"above_bytes": _LOTS})
            first = await instance(client)
            replies = [new, joined, consented, consented_joined]
            assert [(r["request"], r["joined"]) for r in replies] == [
                (1, False),
                (1, True),
                (2, False),
                (2, True),
            ]
            assert [r["instance"] for r in replies] == [first] * len(replies)
            held.release.set()
            await _settled(server.indexer)
        finally:
            held.release.set()
            await server.stop()

        # A restarted daemon hands out the same id again, under another instance.
        server = MediaIndexServer(_indexer(store), sock)
        await server.start()
        try:
            again = await ask(client, root)
            second = await instance(client)
            assert (again["request"], again["instance"]) == (1, second)
            assert second != first
            await _settled(server.indexer)
        finally:
            await server.stop()


def test_the_client_sends_wait_and_consent_only_when_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = MediaIndexClient(tmp_path / "unused.sock")
    sent: list[dict[str, Any]] = []

    def request(payload: dict[str, Any]) -> dict[str, Any]:
        sent.append(payload)
        return {}

    monkeypatch.setattr(client, "request", request)
    client.index_folders(["/a"])
    client.index_folders(
        ["/a"], wait=False, confirm_above_bytes=30_000_000_000, confirmed_roots=["/b"]
    )
    assert not {"wait", "confirm", "confirmed_roots"} & set(sent[0])
    assert (sent[1]["wait"], sent[1]["confirm"], sent[1]["confirmed_roots"]) == (
        False,
        {"above_bytes": 30_000_000_000},
        ["/b"],
    )


@pytest.mark.usefixtures("local_mounts")
async def test_the_consent_estimate_counts_the_work_of_the_requests_own_pool(
    store: MediaIndexStore, tmp_path: Path
) -> None:
    root = tmp_path / "notes"
    [note] = _notes(root, [10])
    indexer = _indexer(store)
    await indexer.index_folders([str(root)], pool="mean")
    # Indexed for "mean", the note is still to index for "max".
    reply = await indexer.index_folders([str(root)], wait=False, pool="max", confirm_above_bytes=0)
    assert (reply["state"], reply["why"], reply["pending_bytes"]) == (
        "needs_consent",
        ["size"],
        note.stat().st_size,
    )
    # Nothing new started: only the first request is listed.
    assert list(await _requests(indexer)) == [1]


@pytest.mark.usefixtures("local_mounts")
async def test_the_consent_estimate_walks_the_folders_the_request_resolved(
    store: MediaIndexStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, big = tmp_path / "notes", tmp_path / "big"
    _notes(root, [])
    _notes(big, [10, 20])
    indexer = _indexer(store)
    real = indexer_module._resolve_roots
    resolved: list[Any] = []

    def resolve_then_swap(roots: Any) -> Any:
        resolved.append(real(roots))
        if len(resolved) == 1:
            # Once resolved, the folder becomes a link to another: the request must not
            # follow it, so neither may its estimate.
            root.rename(tmp_path / "moved")
            root.symlink_to(big)
        return resolved[-1]

    monkeypatch.setattr(indexer_module, "_resolve_roots", resolve_then_swap)
    reply = await indexer.index_folders([str(root)], wait=False, confirm_above_bytes=0)
    assert len(resolved) == 1
    assert (reply["state"], reply["pending_files"], reply["pending_bytes"]) == ("waiting", 0, 0)
    await _settled(indexer)
    assert (await _requests(indexer))[1]["total_files"] == 0
    assert (await indexer.status())["indexing"]["indexed_files"] == 0


async def test_stopping_the_server_cancels_and_drains_background_requests(
    store: MediaIndexStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "notes"
    _notes(root, [10])
    indexer = _indexer(store)
    server = MediaIndexServer(indexer, tmp_path / "unused.sock")
    held = _HeldWalk(monkeypatch)
    fd_ok: list[bool] = []

    def check_fd() -> None:
        # The walk still reads through its folder's descriptor after it is released.
        os.fstat(held.args[1])
        fd_ok.append(True)

    held.then = check_fd
    try:
        reply = await indexer.index_folders([str(root)], wait=False)
        await held.walking()
        stopping = asyncio.ensure_future(server.stop())
        await asyncio.sleep(0.05)
        # Stopping waits for the walk, which the request's descriptor serves.
        assert not stopping.done()
        held.release.set()
        await stopping
        assert fd_ok == [True]
        assert indexer._background == set()
        ended = (await _requests(indexer))[reply["request"]]
        assert (ended["state"], ended["error"]) == ("failed", "cancelled")
    finally:
        held.release.set()


async def test_a_request_cancelled_before_its_first_step_ends_and_frees_its_turn(
    store: MediaIndexStore, tmp_path: Path
) -> None:
    root = tmp_path / "notes"
    _notes(root, [10])
    indexer = _indexer(store)
    reply = await indexer.index_folders([str(root)], wait=False)
    [task] = indexer._background
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    ended = (await _requests(indexer))[reply["request"]]
    assert (ended["state"], ended["error"]) == ("failed", "cancelled")
    res = await asyncio.wait_for(indexer.index_folders([str(root)]), 5)
    assert res["indexed"] == 1


def test_mountinfo_is_read_by_its_literal_delimiters() -> None:
    nbsp = "/mnt/a\u00a0b"
    mounts = _mountinfo(
        ("/", "ext4"),
        (nbsp, "nfs"),
        ("/mnt/t\tx", "cifs"),
        ("/mnt/back\\101", "9p"),
    )
    # A non-breaking space is part of the path, not a field separator.
    assert indexer_module._fstype_of(Path(nbsp) / "x", mounts) == "nfs"
    assert indexer_module._fstype_of(Path("/mnt/t\tx/y"), mounts) == "cifs"
    assert indexer_module._fstype_of(Path("/mnt/back\\101/y"), mounts) == "9p"
    # Optional fields may be absent or several.
    bare = "20 1 0:20 / / rw - ext4 src rw\n21 20 0:21 / /srv rw shared:1 master:2 - nfs4 s rw\n"
    assert indexer_module._fstype_of(Path("/srv/x"), bare) == "nfs4"
    assert indexer_module._fstype_of(Path("/etc"), bare) == "ext4"


def test_a_share_mounted_over_a_local_mount_hides_it() -> None:
    mounts = _mountinfo(
        ("/", "ext4"),
        ("/mnt/share/local", "ext4"),
        ("/mnt/share", "nfs"),
        ("/mnt/share/deeper", "xfs"),
    )
    assert indexer_module._fstype_of(Path("/mnt/share/local/x"), mounts) == "nfs"
    # A mount made on the share afterwards is visible.
    assert indexer_module._fstype_of(Path("/mnt/share/deeper/x"), mounts) == "xfs"
    # Overmounted on the same point: the later one is seen.
    over = _mountinfo(("/", "ext4"), ("/data", "nfs"), ("/data", "ext4"))
    assert indexer_module._fstype_of(Path("/data/x"), over) == "ext4"


async def test_a_pause_reply_that_fails_ends_the_request_failed(
    store: MediaIndexStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "notes"
    _notes(root, [10, 20, 30])
    indexer = _indexer(store)
    paused: list[bool] = []

    async def between_files() -> None:
        [run] = (await indexer.status())["indexing"]["runs"]
        if run["done_files"] == 1 and not paused:
            paused.append(True)
            indexer.pause()

    indexer.set_control_barrier(between_files)
    real = store.count_failed_files

    def count_failed_files(layout_space_id: str) -> int:
        if paused and not indexer._pause_event.is_set():
            raise sqlite3.OperationalError("disk I/O error")
        return real(layout_space_id)

    monkeypatch.setattr(store, "count_failed_files", count_failed_files)
    with pytest.raises(sqlite3.OperationalError):
        await indexer.index_folders([str(root)], batch_size=1)
    ended = (await _requests(indexer))[1]
    assert (ended["state"], ended["error"]) == ("failed", "disk I/O error")
    assert (await _consistent(indexer))["queued"] == []
    await indexer.resume()
    res = await asyncio.wait_for(indexer.index_folders([str(root)]), 5)
    assert res["indexed"] == 2


async def test_an_ended_or_paused_request_keeps_only_its_counters(
    store: MediaIndexStore, tmp_path: Path
) -> None:
    root = tmp_path / "notes"
    _notes(root, [10, 20, 30])
    indexer = _indexer(store)
    res = await indexer.index_folders([str(root)], steps=1, batch_size=1)
    assert (res["state"], res["remaining"]) == ("idle", 2)
    one_step = indexer._requests[1]
    assert (one_step.state, one_step.done_files, one_step.total_files) == ("done", 1, 3)
    assert one_step.left == {}

    paused: list[bool] = []

    async def between_files() -> None:
        [run] = (await indexer.status())["indexing"]["runs"]
        if run["done_files"] == 1 and not paused:
            paused.append(True)
            indexer.pause()

    indexer.set_control_barrier(between_files)
    assert (await indexer.index_folders([str(root)], batch_size=1))["state"] == "paused"
    held = indexer._requests[2]
    assert (held.state, held.done_files, held.total_files) == ("paused", 1, 2)
    assert held.left == {}


async def test_status_reports_a_request_running_as_soon_as_it_is_accepted(
    store: MediaIndexStore, tmp_path: Path
) -> None:
    root = tmp_path / "notes"
    _notes(root, [10])
    indexer = _indexer(store)
    await indexer.index_folders([str(root)], wait=False)
    indexing = await _consistent(indexer)
    assert (indexing["state"], len(indexing["runs"])) == ("running", 1)
    await _settled(indexer)
    assert (await indexer.status())["indexing"]["state"] == "idle"
    indexer.pause()
    await indexer.index_folders([str(root)], wait=False)
    assert (await indexer.status())["indexing"]["state"] == "paused"
    await _settled(indexer)
    assert (await _consistent(indexer))["state"] == "paused"


@pytest.mark.parametrize("started_by", ["resume", "wait_true"])
async def test_stopping_the_server_ends_a_request_a_client_handler_runs(
    store: MediaIndexStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, started_by: str
) -> None:
    root = tmp_path / "notes"
    _notes(root, [10])
    indexer = _indexer(store)
    server = MediaIndexServer(indexer, tmp_path / "unused.sock")
    held = _HeldWalk(monkeypatch)
    fd_ok: list[bool] = []

    def check_fd() -> None:
        # The walk still reads through its folder's descriptor after it is released.
        os.fstat(held.args[1])
        fd_ok.append(True)

    held.then = check_fd
    try:
        if started_by == "resume":
            # A ``wait: false`` request queued by a pause, then run by a client's ``resume``.
            indexer.pause()
            await indexer.index_folders([str(root)], wait=False)
            await _settled(indexer)
            handler = asyncio.ensure_future(indexer.resume())
        else:
            handler = asyncio.ensure_future(indexer.index_folders([str(root)]))
        await held.walking()
        stopping = asyncio.ensure_future(server.stop())
        await asyncio.sleep(0.05)
        # Stopping waits for the walk, which the request's descriptor serves.
        assert not stopping.done()
        held.release.set()
        await stopping
        assert handler.cancelled()
        assert fd_ok == [True]
        ended = (await _requests(indexer))[1]
        assert (ended["state"], ended["error"]) == ("failed", "cancelled")
        # Nothing was committed after the stop began.
        assert (await indexer.status())["indexing"]["indexed_files"] == 0
    finally:
        held.release.set()


@pytest.mark.usefixtures("local_mounts")
async def test_a_consent_estimate_in_flight_when_stopping_admits_nothing(
    store: MediaIndexStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "notes"
    _notes(root, [10])
    indexer = _indexer(store)
    server = MediaIndexServer(indexer, tmp_path / "unused.sock")
    real = indexer._estimate
    gate = asyncio.Event()
    estimating: list[bool] = []

    async def gated(*args: Any, **kwargs: Any) -> dict[str, Any]:
        estimating.append(True)
        await gate.wait()
        return await real(*args, **kwargs)

    monkeypatch.setattr(indexer, "_estimate", gated)
    replies: list[dict[str, Any]] = []

    async def asking() -> None:
        replies.append(
            await indexer.index_folders([str(root)], wait=False, confirm_above_bytes=_LOTS)
        )

    ask = asyncio.ensure_future(asking())
    # It is a client's request: stopping drains it.
    server._client_tasks.add(ask)
    await _until(lambda: len(estimating) == 1)
    stopping = asyncio.ensure_future(server.stop())
    await asyncio.sleep(0.05)
    assert not stopping.done()
    # The estimate ends while the clients drain.
    gate.set()
    await stopping
    with pytest.raises(ProtocolError) as refused:
        await ask
    assert (refused.value.code, replies) == ("shutting_down", [])
    indexing = (await indexer.status())["indexing"]
    assert (indexing["requests"], indexing["indexed_files"]) == ([], 0)
    assert indexer._background == set()


async def test_a_stopping_server_refuses_new_indexing(
    store: MediaIndexStore, tmp_path: Path
) -> None:
    root = tmp_path / "notes"
    _notes(root, [10])
    indexer = _indexer(store)
    indexer.pause()
    await indexer.index_folders([str(root)])
    server = MediaIndexServer(indexer, tmp_path / "unused.sock")
    await server.stop()
    attempts: list[Callable[[], Awaitable[Any]]] = [
        lambda: indexer.index_folders([str(root)]),
        lambda: indexer.index_folders([str(root)], wait=False),
        indexer.resume,
    ]
    for attempt in attempts:
        with pytest.raises(ProtocolError) as refused:
            await attempt()
        assert refused.value.code == "shutting_down"
        assert "shutting down" in refused.value.message
    # The queued request stays queued; nothing else was admitted.
    indexing = await _consistent(indexer)
    assert [(r["request"], r["state"]) for r in indexing["requests"]] == [(1, "paused")]
    assert indexing["indexed_files"] == 0
    # A listener started over the same indexer afterwards does not reopen admission, so it can
    # never admit work an earlier stop() is still draining.
    again = MediaIndexServer(indexer, tmp_path / "again.sock")
    await again.start()
    try:
        with pytest.raises(ProtocolError) as refused:
            await indexer.index_folders([str(root)], wait=False)
        assert refused.value.code == "shutting_down"
    finally:
        await again.stop()
