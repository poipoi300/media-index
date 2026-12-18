"""OmniEVIE stand-ins that worker processes can import: they need neither torch nor omnievie.

``FakeWorkerKit`` is pickled into spawned workers, so its hooks are multiprocessing events,
queues and counters made from the spawn context, which reach a worker only as it starts.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping, Sequence
from multiprocessing.context import SpawnContext
from multiprocessing.queues import Queue
from multiprocessing.sharedctypes import Synchronized
from multiprocessing.synchronize import Event
from typing import Any

import numpy as np
from PIL import Image

from media_index.multivector import MultiVectorRecord, l2_normalize_rows, record_from_unit_vectors
from media_index.omnievie_backend import DecodeFailed, PreparedImage, _decode_or_failure

IMAGE_TOKEN_ID = 99
CRASH = b"crash this worker"


class FakeArray:
    """Minimal torch-like NumPy wrapper so CPU tests need neither torch nor omnievie."""

    def __init__(self, data: np.ndarray) -> None:
        self._arr = np.asarray(data)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._arr.shape

    def bool(self) -> FakeArray:
        return FakeArray(self._arr.astype(bool))

    def contiguous(self) -> FakeArray:
        return FakeArray(np.ascontiguousarray(self._arr))

    def tolist(self) -> Any:
        return self._arr.tolist()

    def numpy(self) -> np.ndarray:
        return self._arr

    def __getitem__(self, item: Any) -> FakeArray:
        if isinstance(item, FakeArray):
            item = item._arr
        return FakeArray(self._arr[item])

    def __eq__(self, other: object) -> FakeArray:  # type: ignore[override]
        val = other._arr if isinstance(other, FakeArray) else other
        return FakeArray(self._arr == val)


def fake_inputs(tags: Sequence[int], batch: int) -> dict[str, Any]:
    """Model inputs of a batch: each image becomes 4 visual tokens (a 4x4 grid) between two
    text tokens, and its tag rides along for the fake forward pass."""
    n = len(tags)
    ids = np.full((n, 6), IMAGE_TOKEN_ID, dtype=np.int64)
    ids[:, 0] = 1
    ids[:, -1] = 2
    return {
        "input_ids": FakeArray(ids),
        "attention_mask": FakeArray(np.ones((n, 6), dtype=np.int64)),
        "image_grid_thw": FakeArray(np.tile(np.array([[1, 4, 4]], dtype=np.int64), (n, 1))),
        "_tags": np.array(tags, dtype=np.float32),
        "_batch": batch,
    }


def tag_rows(tag: int) -> np.ndarray:
    """Deterministic stand-in for ST-HAC pooling: unit rows that depend on the image's tag."""
    rows = np.zeros((3, 64), dtype=np.float32)
    rows[:, 0] = 1.0
    rows[np.arange(3), 1 + (tag + np.arange(3)) % 63] = 1.0
    return l2_normalize_rows(rows)


def tag_record(tag: int) -> bytes:
    return record_from_unit_vectors(tag_rows(tag)).to_bytes()


class FakeWorkerKit:
    """Worker side of the fake model: decodes with the real decoder, tags each image by its
    top-left red value, and pools by tag. ``merge`` runs in the calling process and records
    each batch's tags in ``batch_tags``.

    - ``log`` receives ``(event, pid, detail)``: ``start`` with the worker's
      ``CUDA_VISIBLE_DEVICES``, and ``prepare`` / ``pool`` with the image's tag (a call's
      first image is prepared in the calling process).
    - At ``"prepare:<tag>"`` or ``"pool:<tag>"``, a job sets ``set_at[key]``, then waits for
      ``wait_at[key]``.
    - ``active`` counts the jobs running in workers.
    - ``CRASH`` bytes kill the worker; pooling ``fail_pool_tag`` raises.
    """

    def __init__(
        self,
        ctx: SpawnContext,
        *,
        set_at: Mapping[str, Event] | None = None,
        wait_at: Mapping[str, Event] | None = None,
        fail_pool_tag: int | None = None,
        pool_seconds: float = 0.0,
    ) -> None:
        self.log: Queue[tuple[str, int, Any]] = ctx.Queue()
        self.active: Synchronized[int] = ctx.Value("i", 0)
        self._set_at = dict(set_at or {})
        self._wait_at = dict(wait_at or {})
        self._fail_pool_tag = fail_pool_tag
        self._pool_seconds = pool_seconds
        self.batch_tags: list[list[int]] = []

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["batch_tags"] = []  # the calling process's record, not the workers'
        return state

    def _hook(self, key: str) -> None:
        if key in self._set_at:
            self._set_at[key].set()
        if key in self._wait_at and not self._wait_at[key].wait(timeout=10.0):
            raise AssertionError(f"timed out at {key}")

    def start(self) -> None:
        self.log.put(("start", os.getpid(), os.environ.get("CUDA_VISIBLE_DEVICES")))

    def prepare(
        self, raw: bytes, preprocess: Callable[[list[Image.Image]], Any] | None = None
    ) -> PreparedImage | DecodeFailed:
        _ = preprocess  # the tag stands in for the processor's output
        if raw == CRASH:
            os._exit(3)
        with self.active.get_lock():
            self.active.value += 1
        try:
            image = _decode_or_failure(raw)
            if isinstance(image, DecodeFailed):
                return image
            tag = int(np.asarray(image)[0, 0, 0])
            self.log.put(("prepare", os.getpid(), tag))
            self._hook(f"prepare:{tag}")
            return PreparedImage(image.size, {"tag": tag, "size": image.size})
        finally:
            with self.active.get_lock():
                self.active.value -= 1

    def pool(self, tokens: np.ndarray, grid: list[int]) -> MultiVectorRecord:
        assert grid == [1, 4, 4]
        with self.active.get_lock():
            self.active.value += 1
        try:
            tag = int(tokens[0, 0])
            self.log.put(("pool", os.getpid(), tag))
            self._hook(f"pool:{tag}")
            time.sleep(self._pool_seconds)
            if tag == self._fail_pool_tag:
                raise ValueError("ward failed")
            return record_from_unit_vectors(tag_rows(tag))
        finally:
            with self.active.get_lock():
                self.active.value -= 1

    def merge(self, inputs: Sequence[dict[str, Any]]) -> Any:
        sizes = {enc["size"] for enc in inputs}
        assert len(sizes) == 1, f"mixed sizes in one forward batch: {sizes}"
        tags = [enc["tag"] for enc in inputs]
        self.batch_tags.append(tags)
        return fake_inputs(tags, len(self.batch_tags) - 1)

    def events(self, timeout: float = 2.0) -> list[tuple[str, int, Any]]:
        """Everything logged so far; waits up to ``timeout`` for stragglers in the pipe."""
        out: list[tuple[str, int, Any]] = []
        deadline = time.monotonic() + timeout
        while True:
            try:
                out.append(self.log.get(timeout=max(0.0, deadline - time.monotonic())))
            except Exception:  # queue.Empty
                return out
