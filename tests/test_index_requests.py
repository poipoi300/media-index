"""Daemon-owned index requests: ``index_folders`` with ``wait: false``, followed by id in
``status``, with consent asked before indexing the home folder, ``/``, a network share, or a lot."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from media_index import indexer as indexer_module
from media_index.backend import StubImageBackend
from media_index.client import MediaIndexClient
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
    """A ``/proc/self/mountinfo`` listing ``(mount point, fstype)`` in order."""
    return "".join(
        f"{n} 1 0:{n} / {point.replace(' ', chr(92) + '040')} rw,relatime shared:{n}"
        f" - {fstype} source rw\n"
        for n, (point, fstype) in enumerate(mounts, start=20)
    )


class _HeldWalk:
    """Holds each walk of a folder after it walks, until ``release``; ``then`` runs after."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.walked = threading.Event()
        self.release = threading.Event()
        self.then: Callable[[], None] = lambda: None
        self.calls = 0
        real = indexer_module._discover_files_anchored

        def held(*args: Any, **kwargs: Any) -> Any:
            self.calls += 1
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
    indexing: dict[str, Any] = (await indexer.status())["indexing"]
    indexing = (await indexer.status())["indexing"]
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
    real = indexer.estimate
    gate = asyncio.Event()
    estimating: list[bool] = []

    async def gated(*args: Any, **kwargs: Any) -> dict[str, Any]:
        estimating.append(True)
        await gate.wait()
        return await real(*args, **kwargs)

    monkeypatch.setattr(indexer, "estimate", gated)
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
    assert indexer_module._fstype_of(Path("/srv/data/x"), mounts) == "xfs"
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
