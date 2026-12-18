"""CPU tests for OmniEVIE video segments: preprocessing, forward passes and ST-HAC pooling
overlap across segments (``media-index#84``), with the records of the serial path.

The real-weight check lives in ``tests/test_omnievie_gpu.py``.
"""

from __future__ import annotations

import itertools
import sys
import threading
import time
from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from media_index.multivector import l2_normalize_rows, record_from_unit_vectors
from media_index.omnievie_backend import OmniEVIE4BBackend
from omnievie_fakes import FakeArray, tag_rows

VIDEO_TOKEN_ID = 77
VIDEO_TOKEN_CAP = 3600


class _FakeVideoModel:
    """OmniEVIE stand-in for video segments: each segment becomes 4 video tokens (one 4x4
    temporal group) between two text tokens, and every token's first dimension is the
    segment's tag, the red value of its first frame.

    ``before_preprocess(segment)`` runs at the start of each segment's preprocessing and
    ``before_run(segment)`` at the start of each forward pass.
    """

    video_token_id = VIDEO_TOKEN_ID

    def __init__(
        self,
        before_run: Callable[[int], None] | None = None,
        before_preprocess: Callable[[int], None] | None = None,
    ) -> None:
        self.processor = self
        self.clips: list[int] = []
        self._before_run = before_run
        self._before_preprocess = before_preprocess

    def video(self, clips: Sequence[Sequence[Image.Image]]) -> dict[str, Any]:
        assert len(clips) == 1, "one segment per forward pass"
        segment = len(self.clips)
        if self._before_preprocess is not None:
            self._before_preprocess(segment)
        tag = int(np.asarray(clips[0][0])[0, 0, 0])
        self.clips.append(tag)
        ids = np.full((1, 6), VIDEO_TOKEN_ID, dtype=np.int64)
        ids[:, 0], ids[:, -1] = 1, 2
        return {
            "input_ids": FakeArray(ids),
            "attention_mask": FakeArray(np.ones((1, 6), dtype=np.int64)),
            "video_grid_thw": FakeArray(np.array([[1, 4, 4]], dtype=np.int64)),
            "_tag": tag,
            "_segment": segment,
        }

    def _run(self, enc: dict[str, Any]) -> FakeArray:
        if self._before_run is not None:
            self._before_run(enc["_segment"])
        out = np.zeros((1, 6, 4), dtype=np.float32)
        out[:, :, 0] = enc["_tag"]
        return FakeArray(out)


def _tag_of(tokens: FakeArray) -> int:
    return int(tokens.numpy()[0, 0])


def _segment_pool(tokens: FakeArray, grids: list[list[int]]) -> FakeArray:
    """Deterministic stand-in for ``pooling.video_segment``: rows that depend on the tag."""
    assert grids == [[1, 4, 4]]
    return FakeArray(tag_rows(_tag_of(tokens)))


def _merge(parts: list[FakeArray]) -> FakeArray:
    """Stand-in for ``pooling.merge``: every part's rows, renormalised."""
    return FakeArray(l2_normalize_rows(np.concatenate([p.numpy() for p in parts])))


def _fake_omnievie(
    monkeypatch: pytest.MonkeyPatch,
    video_segment: Callable[[FakeArray, list[list[int]]], FakeArray] = _segment_pool,
) -> None:
    """Install fake ``omnievie.pooling`` and ``omnievie.media`` (the CPU env has neither)."""

    def prepare_frames(frames: Sequence[Image.Image], token_cap: int) -> list[Image.Image]:
        assert token_cap == VIDEO_TOKEN_CAP
        return list(frames)

    pooling = SimpleNamespace(video_segment=video_segment, merge=_merge)
    media = SimpleNamespace(prepare_frames=prepare_frames, VIDEO_TOKEN_CAP=VIDEO_TOKEN_CAP)
    monkeypatch.setitem(sys.modules, "omnievie", SimpleNamespace(pooling=pooling, media=media))


def _backend(model: _FakeVideoModel, **kwargs: Any) -> OmniEVIE4BBackend:
    backend = OmniEVIE4BBackend(allow_gpu=False, **kwargs)
    backend._model = model
    backend._device_loaded = "gpu"
    return backend


def _segments(tags: Sequence[int]) -> list[list[Image.Image]]:
    return [[Image.new("RGB", (64, 48), (tag, 0, 0)) for _ in range(4)] for tag in tags]


def _segment_record(tag: int) -> bytes:
    return record_from_unit_vectors(_merge([FakeArray(tag_rows(tag))]).numpy()).to_bytes()


def _events() -> Callable[[dict[int, threading.Event], int], threading.Event]:
    lock = threading.Lock()

    def event(events: dict[int, threading.Event], key: int) -> threading.Event:
        with lock:
            return events.setdefault(key, threading.Event())

    return event


def _wait(event: threading.Event, what: str) -> None:
    assert event.wait(timeout=5.0), what


TAGS = [10, 20, 30, 40]


def test_segment_pooling_overlaps_the_next_segments_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """media-index#84: segment N's pooling runs on a pooling thread while segment N+1 is on
    the GPU. Forward N+1 waits for pooling N to start, and pooling N waits for forward N+1
    to start, so the test fails unless they overlap."""
    event = _events()
    pooling_started: dict[int, threading.Event] = {}
    forward_started: dict[int, threading.Event] = {}
    pool_threads: set[str] = set()

    def pool(tokens: FakeArray, grids: list[list[int]]) -> FakeArray:
        pool_threads.add(threading.current_thread().name)
        segment = TAGS.index(_tag_of(tokens))
        event(pooling_started, segment).set()
        if segment < len(TAGS) - 1:
            _wait(event(forward_started, segment + 1), f"pooling {segment} blocked a forward")
        return _segment_pool(tokens, grids)

    def before_run(segment: int) -> None:
        event(forward_started, segment).set()
        if segment > 0:
            _wait(event(pooling_started, segment - 1), f"forward {segment} ran before pooling")

    _fake_omnievie(monkeypatch, pool)
    model = _FakeVideoModel(before_run)
    records = _backend(model).encode_video_segments_multi_vector(_segments(TAGS))

    assert model.clips == TAGS
    assert [r.to_bytes() for r in records] == [_segment_record(t) for t in TAGS]
    assert threading.current_thread().name not in pool_threads


def test_next_segment_preprocesses_while_the_gpu_runs_the_current_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """media-index#84: segment N+1's preprocessing runs during forward N. Forward N waits
    for preprocessing N+1 to start, and preprocessing N+1 waits for forward N to start."""
    _fake_omnievie(monkeypatch)
    event = _events()
    preprocess_started: dict[int, threading.Event] = {}
    forward_started: dict[int, threading.Event] = {}
    prep_threads: set[str] = set()

    def before_preprocess(segment: int) -> None:
        prep_threads.add(threading.current_thread().name)
        event(preprocess_started, segment).set()
        if segment > 0:
            _wait(event(forward_started, segment - 1), f"preprocess {segment} ran before forward")

    def before_run(segment: int) -> None:
        event(forward_started, segment).set()
        if segment < len(TAGS) - 1:
            _wait(event(preprocess_started, segment + 1), f"forward {segment} blocked preprocess")

    model = _FakeVideoModel(before_run, before_preprocess)
    record = _backend(model).encode_video_multi_vector(_segments(TAGS))

    assert (
        record.to_bytes()
        == record_from_unit_vectors(
            _merge([FakeArray(tag_rows(t)) for t in TAGS]).numpy()
        ).to_bytes()
    )
    assert threading.current_thread().name not in prep_threads


def test_video_preprocessing_and_forward_take_one_lock_each(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preprocessing holds the processor lock but not the model lock, and the forward pass
    the model lock but not the processor lock, so neither waits for the other kind of work
    (a text query's tokenizer, another call's forward) longer than it must."""
    _fake_omnievie(monkeypatch)
    held: list[tuple[str, bool, bool]] = []

    def free_elsewhere(lock: Any) -> bool:
        """Whether another thread can take ``lock`` now (it does not wait)."""
        result: list[bool] = []

        def probe() -> None:
            took = lock.acquire(blocking=False)
            if took:
                lock.release()
            result.append(took)

        thread = threading.Thread(target=probe)
        thread.start()
        thread.join()
        return result[0]

    def check(stage: str) -> Callable[[int], None]:
        def hook(_: int) -> None:
            held.append(
                (
                    stage,
                    not free_elsewhere(backend._processor_lock),
                    not free_elsewhere(backend._lock),
                )
            )

        return hook

    model = _FakeVideoModel(before_run=check("forward"), before_preprocess=check("preprocess"))
    backend = _backend(model, pool_workers=0)
    backend.encode_video_segments_multi_vector(_segments(TAGS[:2]))
    # The serial path preprocesses segment N+1 before forward N, as the threads may.
    assert sorted(held) == [
        ("forward", False, True),
        ("forward", False, True),
        ("preprocess", True, False),
        ("preprocess", True, False),
    ]


@pytest.mark.parametrize("workers", [0, 1, 4])
def test_video_records_equal_the_serial_path(monkeypatch: pytest.MonkeyPatch, workers: int) -> None:
    """One record per segment, each equal to that segment encoded alone, and the merged record
    of the whole video, byte for byte at any number of pooling threads."""
    _fake_omnievie(monkeypatch)
    tags = [10, 20, 30, 40, 50, 60, 70]
    backend = _backend(_FakeVideoModel(), pool_workers=workers)
    per_segment = backend.encode_video_segments_multi_vector(_segments(tags))
    assert [r.to_bytes() for r in per_segment] == [_segment_record(t) for t in tags]
    alone = [backend.encode_video_multi_vector([s]).to_bytes() for s in _segments(tags)]
    assert alone == [r.to_bytes() for r in per_segment]
    merged = backend.encode_video_multi_vector(_segments(tags))
    expected = record_from_unit_vectors(_merge([FakeArray(tag_rows(t)) for t in tags]).numpy())
    assert merged.to_bytes() == expected.to_bytes()


def test_empty_segments(monkeypatch: pytest.MonkeyPatch) -> None:
    """The merged record skips frameless segments, as before; per-segment records need frames
    in every segment, so a caller cannot misalign records and segments."""
    _fake_omnievie(monkeypatch)
    backend = _backend(_FakeVideoModel())
    with_gap = [*_segments([10]), [], *_segments([30])]
    assert backend.encode_video_multi_vector(with_gap).to_bytes() == (
        backend.encode_video_multi_vector(_segments([10, 30])).to_bytes()
    )
    with pytest.raises(ValueError, match="no decodable frames"):
        backend.encode_video_multi_vector([[], []])
    with pytest.raises(ValueError, match="segment 1 has no frames"):
        backend.encode_video_segments_multi_vector(with_gap)
    assert backend.encode_video_segments_multi_vector([]) == []


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_pooling_jobs_in_flight_never_exceed_the_cap(
    monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    """With pooling slower than the forward passes, the GPU thread waits rather than queue
    more than ``pool_workers`` segments' pooling jobs, however long the video is."""
    lock = threading.Lock()
    finished = [0]
    in_flight: list[int] = []
    full = threading.Event()  # pooling waits until the forward passes have filled the cap

    def slow_pool(tokens: FakeArray, grids: list[list[int]]) -> FakeArray:
        _wait(full, "the forward passes never ran ahead of the pooling")
        time.sleep(0.02)
        with lock:
            finished[0] += 1
        return _segment_pool(tokens, grids)

    def before_run(segment: int) -> None:
        # Segments before this one have all been handed to the pooling threads.
        with lock:
            in_flight.append(segment - finished[0])
            if in_flight[-1] == workers:
                full.set()

    _fake_omnievie(monkeypatch, slow_pool)
    tags = list(range(10, 130, 10))
    records = _backend(
        _FakeVideoModel(before_run), pool_workers=workers
    ).encode_video_segments_multi_vector(_segments(tags))
    assert [r.to_bytes() for r in records] == [_segment_record(t) for t in tags]
    assert max(in_flight) <= workers, in_flight
    assert max(in_flight) == workers  # the forward passes did run ahead of the pooling


@pytest.mark.parametrize("workers", [0, 2])
def test_video_errors_surface_after_every_job_has_stopped(
    monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    """A failed pooling job, preprocessing or forward pass raises only once no pooling or
    preprocessing job of the call is still running, and later segments do not start."""
    lock = threading.Lock()
    active = [0]

    def tracked[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
        def run(*args: P.args, **kwargs: P.kwargs) -> R:
            with lock:
                active[0] += 1
            try:
                time.sleep(0.02)
                return fn(*args, **kwargs)
            finally:
                with lock:
                    active[0] -= 1

        return run

    def pool(tokens: FakeArray, grids: list[list[int]]) -> FakeArray:
        if _tag_of(tokens) == 30:
            raise ValueError("ward failed")
        return _segment_pool(tokens, grids)

    _fake_omnievie(monkeypatch, tracked(pool))
    tags = list(range(10, 130, 10))
    model = _FakeVideoModel()
    with pytest.raises(ValueError, match="ward failed"):
        _backend(model, pool_workers=workers).encode_video_segments_multi_vector(_segments(tags))
    assert active[0] == 0
    assert len(model.clips) < len(tags)  # the call stopped early

    _fake_omnievie(monkeypatch, tracked(_segment_pool))
    for stage in ("preprocess", "forward"):

        def fail_third(segment: int, stage: str = stage) -> None:
            if segment == 2:
                raise RuntimeError(f"{stage} failed")

        if stage == "forward":
            model = _FakeVideoModel(before_run=fail_third)
        else:
            model = _FakeVideoModel(before_preprocess=fail_third)
        model.video = tracked(model.video)  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match=f"{stage} failed"):
            _backend(model, pool_workers=workers).encode_video_segments_multi_vector(
                _segments(tags)
            )
        assert active[0] == 0
        # Segments 0-2, and at most segment 3 preprocessed during forward 2.
        assert len(model.clips) <= 4


def test_video_jobs_end_with_the_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """No preprocessing or pooling thread of a call outlives it."""
    _fake_omnievie(monkeypatch)
    before = set(threading.enumerate())
    _backend(_FakeVideoModel(), pool_workers=4).encode_video_segments_multi_vector(
        _segments([10, 20, 30])
    )
    assert set(threading.enumerate()) <= before


def test_segments_reach_the_gpu_one_at_a_time_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Segments run one per forward pass, in input order, at any number of threads."""
    _fake_omnievie(monkeypatch)
    order: list[int] = []
    model = _FakeVideoModel(before_run=order.append)
    _backend(model, pool_workers=4).encode_video_segments_multi_vector(_segments(TAGS))
    assert order == list(range(len(TAGS)))
    assert all(a < b for a, b in itertools.pairwise(model.clips))
