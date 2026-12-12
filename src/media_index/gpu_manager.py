"""Daemon-side GPU refcounting, NVML self-admission, and TTL yield leases."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from typing import Any, Protocol

from media_index.protocol import DeviceRequest, DeviceUsed, ProtocolError

DEFAULT_HEADROOM_MIB = 2048
MAX_LEASE_TTL_S = 60.0
DEFAULT_LEASE_TTL_S = 30.0
IDLE_LEASE_CAP_S = 60.0


class VramProbe(Protocol):
    """Returns current CUDA driver-free VRAM in bytes, or None if no CUDA GPU."""

    def driver_vram_free_bytes(self) -> int | None: ...


class NvidiaSmiVramProbe:
    """Queries actual CUDA driver-free VRAM via pynvml or nvidia-smi."""

    def __init__(self, device_index: int = 0) -> None:
        self._device_index = device_index
        self._nvml_handle: Any = None
        self._nvml_checked = False

    def _try_nvml(self) -> int | None:
        if not self._nvml_checked:
            self._nvml_checked = True
            try:
                import pynvml  # type: ignore[import-not-found]

                pynvml.nvmlInit()
                self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(self._device_index)
            except Exception:
                self._nvml_handle = None
        if self._nvml_handle is None:
            return None
        try:
            import pynvml

            info = pynvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
            return int(info.free)
        except Exception:
            return None

    def driver_vram_free_bytes(self) -> int | None:
        """Return live driver-free VRAM in bytes, or None if unavailable."""
        nvml_free = self._try_nvml()
        if nvml_free is not None:
            return nvml_free
        exe = shutil.which("nvidia-smi")
        if exe is None:
            return None
        try:
            proc = subprocess.run(
                [
                    exe,
                    f"--id={self._device_index}",
                    "--query-gpu=memory.free",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode != 0:
                return None
            first = proc.stdout.strip().splitlines()[0].strip()
            return int(first) * 1024 * 1024
        except Exception:
            return None


@dataclass(slots=True)
class YieldLease:
    """Active GPU yield_block reservation held by an external GPU consumer."""

    lease_id: str
    client: str
    purpose: str
    created_at: float
    expires_at: float
    active_job: bool
    idle_accumulated_s: float = 0.0
    last_updated_at: float = 0.0


class GpuResourceManager:
    """Coordinates daemon GPU inference against external GPU consumers.

    Every daemon inference RPC automatically increments ``active_gpu_rpcs`` so
    sibling clients (such as Strata) are visible to ``gpu_evict_if_idle``
    without needing explicit lease calls.
    """

    def __init__(
        self,
        *,
        peak_vram_mib: int,
        unload_callback: Callable[[], None],
        is_gpu_resident: Callable[[], bool],
        supports_gpu: bool = True,
        vram_probe: VramProbe | None = None,
        headroom_mib: int = DEFAULT_HEADROOM_MIB,
        clock: Callable[[], float] | None = None,
        unloaded_vram_mib: Callable[[bool], int] | None = None,
    ) -> None:
        """``unloaded_vram_mib(with_audio)``, when given, is the budget of the models a slot
        would still have to load (the audio models only when ``with_audio``); admission then
        needs that much free VRAM plus the headroom instead of the resident/cold rule."""
        self._peak_vram_mib = max(0, int(peak_vram_mib))
        self._unloaded_vram_mib = unloaded_vram_mib
        self._headroom_mib = max(0, int(headroom_mib))
        self._unload_callback = unload_callback
        self._is_gpu_resident = is_gpu_resident
        self._supports_gpu = supports_gpu
        self._vram_probe: VramProbe = vram_probe or NvidiaSmiVramProbe()
        self._clock: Callable[[], float] = clock or time.monotonic

        self._lock = asyncio.Lock()
        self._idle_event = asyncio.Event()
        self._idle_event.set()
        self._active_gpu_rpcs = 0
        self._eviction_waiters = 0
        self._leases: dict[str, YieldLease] = {}

    @property
    def supports_gpu(self) -> bool:
        """Whether the active backend supports CUDA/GPU inference."""
        return self._supports_gpu

    def validate_device_capability(self, requested: DeviceRequest) -> None:
        """Reject explicit ``gpu`` requests on CPU-only backends regardless of cache hits."""
        if requested == "gpu" and not self._supports_gpu:
            raise ProtocolError(
                "gpu_unavailable",
                "Active embedding backend is CPU-only and does not support GPU inference.",
            )

    def _prune_expired(self, now: float) -> None:
        expired = [lid for lid, lease in self._leases.items() if lease.expires_at <= now]
        for lid in expired:
            del self._leases[lid]

    @asynccontextmanager
    async def inference_slot(
        self, requested: DeviceRequest, *, with_audio: bool = False
    ) -> AsyncIterator[DeviceUsed]:
        """Choose CPU vs GPU with NVML self-admission and automatic refcounting.

        ``with_audio`` marks a slot that may also load the audio models."""
        chosen: DeviceUsed = "cpu"
        counted_gpu = False
        async with self._lock:
            now = self._clock()
            self._prune_expired(now)
            blocked = bool(self._leases) or self._eviction_waiters > 0

            if requested == "cpu":
                chosen = "cpu"
            elif not self._supports_gpu:
                if requested == "gpu":
                    raise ProtocolError(
                        "gpu_unavailable",
                        "Active embedding backend is CPU-only and does not support GPU inference.",
                    )
                chosen = "cpu"
            elif blocked:
                if requested == "gpu":
                    raise ProtocolError(
                        "gpu_yield_blocked",
                        "GPU is reserved by an active yield_block lease; use cpu or retry.",
                    )
                chosen = "cpu"
            else:
                # Read residency before sampling free VRAM: a model that finishes loading in
                # between is then either still budgeted or already reflected in the sample.
                if self._unloaded_vram_mib is not None:
                    need_mib = self._unloaded_vram_mib(with_audio) + self._headroom_mib
                elif self._is_gpu_resident():
                    need_mib = self._headroom_mib
                else:
                    need_mib = self._peak_vram_mib + self._headroom_mib
                free_bytes = self._vram_probe.driver_vram_free_bytes()
                admitted = free_bytes is not None and free_bytes >= need_mib * 1024 * 1024

                if admitted:
                    chosen = "gpu"
                    self._active_gpu_rpcs += 1
                    self._idle_event.clear()
                    counted_gpu = True
                elif requested == "gpu":
                    raise ProtocolError(
                        "insufficient_vram",
                        f"Insufficient driver-free VRAM for GPU inference "
                        f"(free={free_bytes}, need={need_mib} MiB "
                        f"including {self._headroom_mib} MiB margin).",
                    )
                else:
                    chosen = "cpu"

        try:
            yield chosen
        finally:
            if counted_gpu:
                async with self._lock:
                    self._active_gpu_rpcs = max(0, self._active_gpu_rpcs - 1)
                    if self._active_gpu_rpcs == 0:
                        self._idle_event.set()

    async def evict_if_idle(
        self,
        *,
        client: str,
        wait_s: float = 5.0,
        ttl_s: float = DEFAULT_LEASE_TTL_S,
        active_job: bool = True,
    ) -> dict[str, Any]:
        """Wait for active GPU RPCs to drain, acquire yield_block, and unload CUDA."""
        if not client.strip():
            raise ProtocolError("invalid_request", "client must be a non-empty string")
        bounded_wait = max(0.0, min(float(wait_s), 60.0))
        bounded_ttl = max(1.0, min(float(ttl_s), MAX_LEASE_TTL_S))

        deadline = self._clock() + bounded_wait
        async with self._lock:
            self._eviction_waiters += 1

        try:
            while True:
                async with self._lock:
                    self._prune_expired(self._clock())
                    if self._active_gpu_rpcs == 0:
                        self._unload_callback()
                        free_bytes = self._vram_probe.driver_vram_free_bytes()
                        # Start the lease clock AFTER unload & telemetry so the
                        # client receives its full TTL.
                        issued_at = self._clock()
                        lease_id = str(uuid.uuid4())
                        self._leases[lease_id] = YieldLease(
                            lease_id=lease_id,
                            client=client,
                            purpose="yield_block",
                            created_at=issued_at,
                            expires_at=issued_at + bounded_ttl,
                            active_job=active_job,
                            idle_accumulated_s=0.0,
                            last_updated_at=issued_at,
                        )
                        return {
                            "lease_id": lease_id,
                            "gpu_resident": self._is_gpu_resident(),
                            "driver_vram_free_bytes": free_bytes,
                            "blocking_rpcs": 0,
                        }
                    blocking = self._active_gpu_rpcs

                remaining = deadline - self._clock()
                if remaining <= 0.0:
                    return {
                        "lease_id": None,
                        "gpu_resident": self._is_gpu_resident(),
                        "driver_vram_free_bytes": self._vram_probe.driver_vram_free_bytes(),
                        "blocking_rpcs": blocking,
                    }
                with suppress(TimeoutError):
                    await asyncio.wait_for(self._idle_event.wait(), timeout=min(remaining, 0.1))
        finally:
            async with self._lock:
                self._eviction_waiters = max(0, self._eviction_waiters - 1)

    async def renew_lease(
        self,
        *,
        lease_id: str,
        ttl_s: float = DEFAULT_LEASE_TTL_S,
        active_job: bool = True,
    ) -> dict[str, Any]:
        """Extend an active yield_block lease; caps idle holds at 60 s."""
        bounded_ttl = max(1.0, min(float(ttl_s), MAX_LEASE_TTL_S))
        async with self._lock:
            now = self._clock()
            self._prune_expired(now)
            lease = self._leases.get(lease_id)
            if lease is None:
                raise ProtocolError(
                    "lease_not_found", f"Lease {lease_id!r} does not exist or expired"
                )
            elapsed = max(0.0, now - lease.last_updated_at)
            if not lease.active_job:
                lease.idle_accumulated_s += elapsed
            lease.active_job = active_job
            lease.last_updated_at = now
            if not lease.active_job:
                remaining_idle = IDLE_LEASE_CAP_S - lease.idle_accumulated_s
                if remaining_idle <= 0.0:
                    del self._leases[lease_id]
                    raise ProtocolError(
                        "idle_lease_cap_exceeded",
                        f"Idle yield_block exceeded {IDLE_LEASE_CAP_S:.0f} s cap; released.",
                    )
                bounded_ttl = min(bounded_ttl, remaining_idle)
            lease.expires_at = now + bounded_ttl
            return {
                "lease_id": lease_id,
                "renewed": True,
                "expires_in_s": round(lease.expires_at - now, 3),
                "active_job": lease.active_job,
            }

    async def release_lease(self, lease_id: str) -> dict[str, Any]:
        """Release a yield_block lease immediately (idempotent)."""
        async with self._lock:
            self._prune_expired(self._clock())
            removed = self._leases.pop(lease_id, None) is not None
            return {
                "lease_id": lease_id,
                "released": removed,
                "active_lease_count": len(self._leases),
            }

    async def has_active_yield_block(self) -> bool:
        """Return whether any unexpired yield_block lease is currently held."""
        async with self._lock:
            self._prune_expired(self._clock())
            return bool(self._leases) or self._eviction_waiters > 0

    def should_yield_gpu(self) -> bool:
        """Fast non-blocking check for GPU worker loops to yield their slot between batches."""
        if self._eviction_waiters > 0:
            return True
        if not self._leases:
            return False
        now = self._clock()
        return any(lease.expires_at > now for lease in tuple(self._leases.values()))

    async def status_dict(self) -> dict[str, Any]:
        """Return GPU and lease telemetry for the ``status`` command."""
        async with self._lock:
            now = self._clock()
            self._prune_expired(now)
            leases = [
                {
                    "lease_id": lease.lease_id,
                    "client": lease.client,
                    "purpose": lease.purpose,
                    "expires_in_s": round(max(0.0, lease.expires_at - now), 3),
                    "active_job": lease.active_job,
                }
                for lease in self._leases.values()
            ]
            return {
                "gpu_resident": self._is_gpu_resident(),
                "supports_gpu": self._supports_gpu,
                "driver_vram_free_bytes": self._vram_probe.driver_vram_free_bytes(),
                "peak_vram_mib": self._peak_vram_mib,
                "active_gpu_rpcs": self._active_gpu_rpcs,
                "active_leases": leases,
            }
