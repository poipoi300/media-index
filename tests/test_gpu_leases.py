"""Tests for automatic RPC refcounting, NVML self-admission, and yield_block leases."""

from __future__ import annotations

import asyncio
import threading

import pytest

from media_index.gpu_manager import GpuResourceManager
from media_index.indexer import _run_in_thread_shielded
from media_index.protocol import ProtocolError


class FakeVramProbe:
    def __init__(self, free_mib: int | None) -> None:
        self.free_mib = free_mib

    def driver_vram_free_bytes(self) -> int | None:
        if self.free_mib is None:
            return None
        return self.free_mib * 1024 * 1024


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, delta: float) -> None:
        self.now += delta


async def test_nvml_self_admission_routes_auto_to_cpu_when_tight() -> None:
    resident = False
    probe = FakeVramProbe(free_mib=1500)  # needs 512 + 2048 = 2560 MiB
    mgr = GpuResourceManager(
        peak_vram_mib=512,
        unload_callback=lambda: None,
        is_gpu_resident=lambda: resident,
        vram_probe=probe,
    )

    async with mgr.inference_slot("auto") as dev:
        assert dev == "cpu"

    with pytest.raises(ProtocolError) as exc_info:
        async with mgr.inference_slot("gpu"):
            pass
    assert exc_info.value.code == "insufficient_vram"

    probe.free_mib = 12000
    async with mgr.inference_slot("auto") as dev:
        assert dev == "gpu"
        status = await mgr.status_dict()
        assert status["active_gpu_rpcs"] == 1
    assert (await mgr.status_dict())["active_gpu_rpcs"] == 0


async def test_cpu_only_backend_rejects_explicit_gpu_and_routes_auto_to_cpu() -> None:
    mgr = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=lambda: None,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
        vram_probe=FakeVramProbe(free_mib=24000),
    )
    async with mgr.inference_slot("auto") as dev:
        assert dev == "cpu"
    with pytest.raises(ProtocolError) as exc_info:
        async with mgr.inference_slot("gpu"):
            pass
    assert exc_info.value.code == "gpu_unavailable"


async def test_gpu_only_backend_never_falls_back_to_cpu() -> None:
    probe = FakeVramProbe(free_mib=1000)  # needs 512 + 2048 MiB
    mgr = GpuResourceManager(
        peak_vram_mib=512,
        unload_callback=lambda: None,
        is_gpu_resident=lambda: False,
        supports_cpu=False,
        vram_probe=probe,
    )
    with pytest.raises(ProtocolError) as exc_info:
        async with mgr.inference_slot("auto"):
            pass
    assert exc_info.value.code == "insufficient_vram"

    with pytest.raises(ProtocolError) as exc_info:
        async with mgr.inference_slot("cpu"):
            pass
    assert exc_info.value.code == "invalid_request"
    with pytest.raises(ProtocolError):
        mgr.validate_device_capability("cpu")
    with pytest.raises(ProtocolError):
        await mgr.predict_devices("cpu")

    probe.free_mib = 24000
    assert await mgr.predict_devices("auto") == ("gpu", "gpu")
    async with mgr.inference_slot("auto") as dev:
        assert dev == "gpu"

    lease = await mgr.evict_if_idle(client="renderer", wait_s=1.0, ttl_s=30.0)
    assert lease["lease_id"] is not None
    with pytest.raises(ProtocolError) as exc_info:
        async with mgr.inference_slot("auto"):
            pass
    assert exc_info.value.code == "gpu_yield_blocked"
    await mgr.release_lease(lease["lease_id"])


async def test_evict_if_idle_waits_for_in_flight_strata_rpc() -> None:
    resident = True
    unloaded = 0

    def unload() -> None:
        nonlocal resident, unloaded
        resident = False
        unloaded += 1

    probe = FakeVramProbe(free_mib=16000)
    mgr = GpuResourceManager(
        peak_vram_mib=512,
        unload_callback=unload,
        is_gpu_resident=lambda: resident,
        vram_probe=probe,
    )

    entered = asyncio.Event()
    release_rpc = asyncio.Event()

    async def strata_search_rpc() -> None:
        async with mgr.inference_slot("auto") as dev:
            assert dev == "gpu"
            entered.set()
            await release_rpc.wait()

    rpc_task = asyncio.create_task(strata_search_rpc())
    await entered.wait()

    timed_out = await mgr.evict_if_idle(client="explorer", wait_s=0.02, ttl_s=30.0)
    assert timed_out["lease_id"] is None
    assert timed_out["blocking_rpcs"] == 1
    assert resident is True
    assert unloaded == 0

    evict_task = asyncio.create_task(mgr.evict_if_idle(client="explorer", wait_s=2.0, ttl_s=30.0))
    await asyncio.sleep(0.02)
    release_rpc.set()
    await rpc_task

    res = await evict_task
    assert res["lease_id"] is not None
    assert res["gpu_resident"] is False
    assert res["blocking_rpcs"] == 0
    assert unloaded == 1

    async with mgr.inference_slot("auto") as dev:
        assert dev == "cpu"
    with pytest.raises(ProtocolError) as exc_info:
        async with mgr.inference_slot("gpu"):
            pass
    assert exc_info.value.code == "gpu_yield_blocked"

    rel = await mgr.release_lease(res["lease_id"])
    assert rel["released"] is True
    async with mgr.inference_slot("auto") as dev:
        assert dev == "gpu"


async def test_concurrent_eviction_waiters_do_not_reopen_gpu_on_timeout() -> None:
    resident = True
    mgr = GpuResourceManager(
        peak_vram_mib=512,
        unload_callback=lambda: None,
        is_gpu_resident=lambda: resident,
        vram_probe=FakeVramProbe(free_mib=16000),
    )
    entered = asyncio.Event()
    release_rpc = asyncio.Event()

    async def slow_rpc() -> None:
        async with mgr.inference_slot("auto"):
            entered.set()
            await release_rpc.wait()

    rpc = asyncio.create_task(slow_rpc())
    await entered.wait()

    long_waiter = asyncio.create_task(mgr.evict_if_idle(client="a", wait_s=2.0, ttl_s=30.0))
    await asyncio.sleep(0.01)
    short_res = await mgr.evict_if_idle(client="b", wait_s=0.01, ttl_s=30.0)
    assert short_res["lease_id"] is None

    # Even after short waiter timed out, long_waiter still blocks new GPU admission.
    async with mgr.inference_slot("auto") as dev:
        assert dev == "cpu"

    release_rpc.set()
    await rpc
    long_res = await long_waiter
    assert long_res["lease_id"] is not None


async def test_lease_ttl_starts_after_unload_and_telemetry() -> None:
    clock = FakeClock(500.0)

    def slow_unload() -> None:
        clock.advance(4.0)

    class SlowProbe:
        def driver_vram_free_bytes(self) -> int:
            clock.advance(1.0)
            return 16000 * 1024 * 1024

    mgr = GpuResourceManager(
        peak_vram_mib=512,
        unload_callback=slow_unload,
        is_gpu_resident=lambda: False,
        vram_probe=SlowProbe(),
        clock=clock,
    )
    res = await mgr.evict_if_idle(client="explorer", wait_s=1.0, ttl_s=10.0)
    assert res["lease_id"] is not None
    # Clock is at 505.0 after unload+probe; TTL of 10 s must run until 515.0, not 510.0.
    clock.advance(8.0)
    assert await mgr.has_active_yield_block() is True
    clock.advance(3.0)
    assert await mgr.has_active_yield_block() is False


async def test_lease_ttl_expiry_and_idle_vs_active_job_renewal() -> None:
    clock = FakeClock(1000.0)
    resident = True

    def unload() -> None:
        nonlocal resident
        resident = False

    mgr = GpuResourceManager(
        peak_vram_mib=512,
        unload_callback=unload,
        is_gpu_resident=lambda: resident,
        vram_probe=FakeVramProbe(free_mib=20000),
        clock=clock,
    )

    res = await mgr.evict_if_idle(client="explorer", wait_s=1.0, ttl_s=30.0, active_job=True)
    lease_id = res["lease_id"]
    assert lease_id is not None

    for _ in range(4):
        clock.advance(20.0)
        renewed = await mgr.renew_lease(lease_id=lease_id, ttl_s=30.0, active_job=True)
        assert renewed["renewed"] is True

    await mgr.renew_lease(lease_id=lease_id, ttl_s=30.0, active_job=False)
    clock.advance(25.0)
    await mgr.renew_lease(lease_id=lease_id, ttl_s=30.0, active_job=False)
    clock.advance(25.0)
    capped = await mgr.renew_lease(lease_id=lease_id, ttl_s=30.0, active_job=False)
    assert capped["expires_in_s"] == pytest.approx(10.0)
    clock.advance(10.0)
    assert await mgr.has_active_yield_block() is False
    with pytest.raises(ProtocolError) as exc_info:
        await mgr.renew_lease(lease_id=lease_id, ttl_s=30.0, active_job=False)
    assert exc_info.value.code == "lease_not_found"

    res2 = await mgr.evict_if_idle(client="explorer", wait_s=1.0, ttl_s=15.0, active_job=True)
    assert res2["lease_id"] is not None
    assert await mgr.has_active_yield_block() is True
    clock.advance(16.0)
    assert await mgr.has_active_yield_block() is False


async def test_cancelled_worker_still_holds_gpu_slot_until_thread_exits() -> None:
    started = threading.Event()
    allow_finish = threading.Event()
    finished = threading.Event()

    def blocking_gpu_work() -> str:
        started.set()
        allow_finish.wait(timeout=2.0)
        finished.set()
        return "done"

    mgr = GpuResourceManager(
        peak_vram_mib=256,
        unload_callback=lambda: None,
        is_gpu_resident=lambda: False,
        vram_probe=FakeVramProbe(free_mib=16000),
    )

    async def rpc() -> None:
        async with mgr.inference_slot("gpu"):
            await _run_in_thread_shielded(blocking_gpu_work)

    task = asyncio.create_task(rpc())
    while not started.is_set():
        await asyncio.sleep(0.005)
    # Repeated cancellations must still keep the GPU slot held until the worker exits (R7).
    task.cancel()
    await asyncio.sleep(0.02)
    assert (await mgr.status_dict())["active_gpu_rpcs"] == 1
    task.cancel()
    await asyncio.sleep(0.02)
    assert (await mgr.status_dict())["active_gpu_rpcs"] == 1
    allow_finish.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert finished.is_set()
    assert (await mgr.status_dict())["active_gpu_rpcs"] == 0


async def test_admission_budgets_the_models_a_slot_still_has_to_load() -> None:
    """Embedding model resident, audio models not: an audio slot must cover their budget."""
    probe = FakeVramProbe(free_mib=3000)
    mgr = GpuResourceManager(
        peak_vram_mib=7168 + 4864,
        unload_callback=lambda: None,
        is_gpu_resident=lambda: True,
        vram_probe=probe,
        unloaded_vram_mib=lambda with_audio: 4864 if with_audio else 0,
    )
    async with mgr.inference_slot("auto") as dev:
        assert dev == "gpu"
    async with mgr.inference_slot("auto", with_audio=True) as dev:
        assert dev == "cpu"
    probe.free_mib = 4864 + 2048
    async with mgr.inference_slot("auto", with_audio=True) as dev:
        assert dev == "gpu"


async def test_admission_reads_residency_before_sampling_free_vram() -> None:
    """A concurrent load finishing between the two reads must not drop its budget."""
    state = {"resident": False}

    class LoadFinishesDuringProbe:
        def driver_vram_free_bytes(self) -> int:
            free = 3000 * 1024 * 1024  # sampled before the other slot's model landed
            state["resident"] = True
            return free

    mgr = GpuResourceManager(
        peak_vram_mib=7168,
        unload_callback=lambda: None,
        is_gpu_resident=lambda: state["resident"],
        vram_probe=LoadFinishesDuringProbe(),
        unloaded_vram_mib=lambda _audio: 0 if state["resident"] else 7168,
    )
    async with mgr.inference_slot("auto") as dev:
        assert dev == "cpu"


async def test_idle_auto_unload_fires_when_no_work_queued_and_cancels_on_new_slot() -> None:
    """GPU models unload automatically after idle grace unless new work arrives."""
    resident = {"value": False}
    unloads = {"count": 0}
    pending = {"queued": False}

    def unload() -> None:
        unloads["count"] += 1
        resident["value"] = False

    mgr = GpuResourceManager(
        peak_vram_mib=256,
        unload_callback=unload,
        is_gpu_resident=lambda: resident["value"],
        vram_probe=FakeVramProbe(free_mib=16000),
        idle_unload_s=0.04,
        has_pending_work=lambda: pending["queued"],
    )

    # First RPC loads model; a second RPC arriving within grace cancels the unload timer.
    async with mgr.inference_slot("gpu"):
        resident["value"] = True
    await asyncio.sleep(0.015)
    assert resident["value"] is True
    async with mgr.inference_slot("gpu"):
        assert unloads["count"] == 0

    # Pending queued work prevents unload even after grace expires.
    pending["queued"] = True
    mgr.schedule_idle_unload(delay_s=0.02)
    await asyncio.sleep(0.05)
    assert resident["value"] is True
    assert unloads["count"] == 0

    # Once queued work drains, post-index unload frees VRAM cleanly.
    pending["queued"] = False
    mgr.schedule_idle_unload(delay_s=0.02)
    await asyncio.sleep(0.06)
    assert resident["value"] is False
    assert unloads["count"] == 1


async def test_idle_unload_holds_lock_until_unload_worker_finishes_on_cancel() -> None:
    """Cancelling an in-flight idle unload must not admit a GPU slot before unload finishes."""
    import threading

    unload_started = threading.Event()
    allow_unload_finish = threading.Event()
    unload_finished = threading.Event()
    resident = {"value": True}

    def slow_unload() -> None:
        unload_started.set()
        allow_unload_finish.wait(timeout=5.0)
        resident["value"] = False
        unload_finished.set()

    mgr = GpuResourceManager(
        peak_vram_mib=256,
        unload_callback=slow_unload,
        is_gpu_resident=lambda: resident["value"],
        vram_probe=FakeVramProbe(free_mib=16000),
        idle_unload_s=0.0,
    )
    mgr.schedule_idle_unload(delay_s=0.0)
    while not unload_started.is_set():
        await asyncio.sleep(0.005)

    # Cancel while slow_unload is running and try to enter a GPU slot concurrently.
    mgr.cancel_idle_unload()
    slot_entered = asyncio.Event()

    async def acquire_slot() -> None:
        async with mgr.inference_slot("gpu"):
            assert unload_finished.is_set(), "GPU slot entered while unload was still running"
            slot_entered.set()

    slot_task = asyncio.create_task(acquire_slot())
    await asyncio.sleep(0.02)
    assert not slot_entered.is_set()
    allow_unload_finish.set()
    await slot_task
    assert slot_entered.is_set()
