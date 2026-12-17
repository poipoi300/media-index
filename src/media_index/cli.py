"""Command-line interface for media-index."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import sqlite3
import sys
from pathlib import Path
from types import FrameType

from media_index.audio import (
    DEFAULT_ASR_MODEL,
    AsrBackend,
    AudioCaptioner,
    AudioPipelineOptions,
    FasterWhisperAsrBackend,
    GpuAudioModel,
)
from media_index.backend import (
    DEFAULT_EMBEDDING_MODEL_ID,
    BackendKind,
    create_backend,
    transformers_available,
)
from media_index.client import MediaIndexClient
from media_index.gpu_manager import DEFAULT_IDLE_UNLOAD_S, GpuResourceManager
from media_index.indexer import MediaIndexer
from media_index.server import MediaIndexServer, default_db_path, default_socket_path
from media_index.sound_captioners import CompositeAudioCaptioner, iter_gpu_audio_models
from media_index.store import MediaIndexStore


def _resolve_backend_kind(cli_value: str | None) -> BackendKind:
    raw = cli_value if cli_value is not None else os.environ.get("MEDIA_INDEX_BACKEND", "")
    cleaned = raw.strip().lower()
    if not cleaned:
        return "transformers"
    if cleaned == "transformers":
        return "transformers"
    if cleaned == "stub":
        return "stub"
    raise ValueError(f"Invalid backend {raw!r}: expected 'transformers' or 'stub'.")


def _resolve_model_id(cli_value: str | None) -> str | None:
    raw = cli_value if cli_value is not None else os.environ.get("MEDIA_INDEX_MODEL", "")
    cleaned = raw.strip()
    return cleaned or None


def _faster_whisper_available() -> bool:
    """Whether faster-whisper and its CTranslate2 engine import (not just whether installed)."""
    try:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]  # noqa: F401
    except (ImportError, OSError):
        return False
    return True


def _resolve_asr(cli_value: str | None) -> AsrBackend | None:
    """faster-whisper ASR from ``--asr``/``MEDIA_INDEX_ASR``: a model size, or ``none``.

    Defaults to ``small`` (the ``media-index#3`` pick) when faster-whisper is installed. It runs
    on the device the GPU slot grants, budgeted and evicted with the embedding backend.
    """
    raw = cli_value if cli_value is not None else os.environ.get("MEDIA_INDEX_ASR", "")
    model = raw.strip()
    if not model:
        if not _faster_whisper_available():
            return None
        model = DEFAULT_ASR_MODEL
    if model.lower() == "none":
        return None
    return FasterWhisperAsrBackend(model)


def _resolve_captioner(cli_value: str | None) -> AudioCaptioner | None:
    """``--audio-captioner``/``MEDIA_INDEX_AUDIO_CAPTIONER``: ``paraspeechclap`` (the
    ``media-index#3`` pick, default when torch and transformers are installed) or
    ``deterministic``."""
    raw = cli_value if cli_value is not None else os.environ.get("MEDIA_INDEX_AUDIO_CAPTIONER", "")
    name = raw.strip().lower()
    if not name:
        name = "paraspeechclap" if transformers_available() else "deterministic"
    if name == "deterministic":
        return None
    if name == "paraspeechclap":
        from media_index.audio_captioners import ParaSpeechClapCaptioner

        return ParaSpeechClapCaptioner()
    raise ValueError(
        f"Invalid audio captioner {raw!r}: expected 'deterministic' or 'paraspeechclap'."
    )


def _resolve_sound_captioner(cli_value: str | None) -> AudioCaptioner | None:
    """``--audio-sound-captioner``/``MEDIA_INDEX_AUDIO_SOUND_CAPTIONER``: ``none`` (default)
    or ``moss-4b`` (the ``media-index#16`` additive non-speech sound & music pass)."""
    raw = (
        cli_value
        if cli_value is not None
        else os.environ.get("MEDIA_INDEX_AUDIO_SOUND_CAPTIONER", "")
    )
    name = raw.strip().lower()
    if not name or name == "none":
        return None
    if name == "moss-4b":
        from media_index.sound_captioners import MossAudio4BCaptioner

        return MossAudio4BCaptioner()
    raise ValueError(f"Invalid audio sound captioner {raw!r}: expected 'none' or 'moss-4b'.")


def _compose_audio_captioner(
    voice_captioner: AudioCaptioner | None,
    sound_captioner: AudioCaptioner | None,
) -> AudioCaptioner | None:
    """Combine voice and additive sound captioners while keeping single-pass defaults unchanged."""
    if sound_captioner is None:
        return voice_captioner
    if voice_captioner is None:
        return sound_captioner
    return CompositeAudioCaptioner(voice_captioner, sound_captioner)


def _resolve_peak_vram_mib(cli_value: int | None) -> int | None:
    if cli_value is not None:
        if cli_value < 0:
            raise ValueError(f"--peak-vram-mib must be >= 0, got {cli_value}")
        return cli_value
    raw = os.environ.get("MEDIA_INDEX_PEAK_VRAM_MIB", "").strip()
    if not raw:
        return None
    try:
        parsed = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"MEDIA_INDEX_PEAK_VRAM_MIB must be a non-negative integer, got {raw!r}"
        ) from exc
    if parsed < 0:
        raise ValueError(f"MEDIA_INDEX_PEAK_VRAM_MIB must be >= 0, got {parsed}")
    return parsed


def _resolve_idle_unload_s(cli_value: str | None) -> float | None:
    raw = (
        cli_value
        if cli_value is not None
        else os.environ.get("MEDIA_INDEX_IDLE_UNLOAD_S", "").strip()
    )
    if not raw:
        return DEFAULT_IDLE_UNLOAD_S
    if raw.lower() in {"off", "none", "false", "disabled"}:
        return None
    try:
        parsed = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"MEDIA_INDEX_IDLE_UNLOAD_S / --idle-unload-s must be a non-negative number "
            f"or 'off', got {raw!r}"
        ) from exc
    if parsed < 0.0:
        raise ValueError(f"--idle-unload-s must be >= 0 or 'off', got {raw!r}")
    return parsed


def _build_runtime(
    db_path: Path,
    *,
    backend_kind: BackendKind = "transformers",
    model_id: str | None = None,
    peak_vram_mib: int | None = None,
    allow_gpu: bool = True,
    asr: AsrBackend | None = None,
    captioner: AudioCaptioner | None = None,
    sound_captioner: AudioCaptioner | None = None,
    idle_unload_s: float | None = DEFAULT_IDLE_UNLOAD_S,
) -> tuple[MediaIndexStore, MediaIndexer]:
    backend = create_backend(
        backend_kind,
        model_id=model_id,
        peak_vram_mib=peak_vram_mib,
        allow_gpu=allow_gpu,
    )
    store = MediaIndexStore(db_path)
    effective_captioner = _compose_audio_captioner(captioner, sound_captioner)
    # Audio models share the GPU slot, so their memory counts toward admission and a yield
    # lease or eviction unloads them with the embedding backend. Expanding leaf GPU models
    # ensures composite voice+sound captioners budget and evict each model individually.
    audio_gpu: list[GpuAudioModel] = list(iter_gpu_audio_models(asr, effective_captioner))

    def unload_all() -> None:
        backend.unload_gpu()
        for audio_model in audio_gpu:
            audio_model.unload_gpu()

    def unloaded_vram_mib(with_audio: bool) -> int:
        need = 0 if backend.gpu_resident else backend.peak_vram_mib
        if with_audio:
            need += sum(m.peak_vram_mib for m in audio_gpu if not m.gpu_resident)
        return need

    gpu = GpuResourceManager(
        peak_vram_mib=backend.peak_vram_mib
        + (sum(m.peak_vram_mib for m in audio_gpu) if backend.supports_gpu else 0),
        unload_callback=unload_all,
        is_gpu_resident=lambda: backend.gpu_resident or any(m.gpu_resident for m in audio_gpu),
        supports_gpu=backend.supports_gpu,
        supports_cpu=getattr(backend, "supports_cpu", True),
        unloaded_vram_mib=unloaded_vram_mib,
        idle_unload_s=idle_unload_s,
    )
    indexer = MediaIndexer(
        store=store,
        backend=backend,
        gpu=gpu,
        audio_options=AudioPipelineOptions(asr=asr, captioner=effective_captioner),
    )
    return store, indexer


async def _run_daemon(
    socket_path: Path,
    store: MediaIndexStore,
    indexer: MediaIndexer,
) -> None:
    server = MediaIndexServer(indexer, socket_path)
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop_event.set)
    await server.start()
    try:
        await stop_event.wait()
    finally:
        await server.stop()
        store.close()


def _non_negative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected integer, got {value!r}") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {parsed}")
    return parsed


def _add_embedding_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backend",
        choices=("transformers", "stub"),
        default=None,
        help="Embedding backend (default: MEDIA_INDEX_BACKEND or 'transformers')",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Hugging Face model ID: a transformers layout model, or tencent/OmniEVIE-4B for "
        f"its multi-vector backend (default: {DEFAULT_EMBEDDING_MODEL_ID})",
    )
    parser.add_argument(
        "--peak-vram-mib",
        type=_non_negative_int,
        default=None,
        help="Override calibrated peak GPU VRAM budget in MiB for NVML self-admission",
    )


def _add_backend_arguments(parser: argparse.ArgumentParser) -> None:
    _add_embedding_arguments(parser)
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Disable CUDA and run the layout backend strictly on CPU",
    )
    parser.add_argument(
        "--asr",
        default=None,
        help="faster-whisper model for audio transcripts, or 'none' "
        f"(default: MEDIA_INDEX_ASR, else '{DEFAULT_ASR_MODEL}' when faster-whisper is installed)",
    )
    parser.add_argument(
        "--audio-captioner",
        choices=("deterministic", "paraspeechclap"),
        default=None,
        help="Audio window captioner (default: MEDIA_INDEX_AUDIO_CAPTIONER, else "
        "'paraspeechclap' when torch and transformers are installed)",
    )
    parser.add_argument(
        "--audio-sound-captioner",
        choices=("none", "moss-4b"),
        default=None,
        help="Optional additive non-speech sound & music description pass next to voice tags "
        "(default: MEDIA_INDEX_AUDIO_SOUND_CAPTIONER or 'none'; 'moss-4b' adds ~12 GiB VRAM "
        "on GPU alongside the embedding and voice models)",
    )
    parser.add_argument(
        "--idle-unload-s",
        default=None,
        help="Seconds of inactivity with no queued jobs before unloading GPU models, "
        f"or 'off' to keep models resident (default: {DEFAULT_IDLE_UNLOAD_S:g}s; "
        "indexing queue drain unloads after at most 2s)",
    )


def _interrupt_enrichment(_signum: int, _frame: FrameType | None) -> None:
    raise KeyboardInterrupt


def _enrich_audio(args: argparse.Namespace) -> int:
    from media_index.qwen3_omni import Qwen3OmniCaptioner, enrich_audio_store

    try:
        if not args.db.is_file():
            raise ValueError(f"Index database not found: {args.db}. Run media-index index first.")
        captioner = Qwen3OmniCaptioner(
            python_executable=args.qwen3_omni_python
            or os.environ.get("MEDIA_INDEX_QWEN3_OMNI_PYTHON")
            or None,
            model_id=args.qwen3_omni_model,
            batch_size=args.qwen3_omni_batch_size,
            startup_timeout_s=args.qwen3_omni_startup_timeout_s,
            request_timeout_s=args.qwen3_omni_timeout_s,
        )
        captioner.preflight()
        backend = create_backend(
            _resolve_backend_kind(args.backend),
            model_id=_resolve_model_id(args.model),
            peak_vram_mib=_resolve_peak_vram_mib(args.peak_vram_mib),
            allow_gpu=args.device != "cpu",
            local_files_only=True,
        )
        store = MediaIndexStore(args.db)
        try:
            result = enrich_audio_store(
                store,
                backend,
                captioner,
                roots=args.roots,
                excludes=args.exclude,
                pool=args.pool,
                embed_device=args.device,
                max_files=args.max_files,
            )
        finally:
            store.close()
    except KeyboardInterrupt:
        print("media-index: audio enrichment cancelled", file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        print(f"media-index: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(result, indent=2))
    return 2 if result["errors"] or result["modified"] else 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``media-index`` CLI."""
    parser = argparse.ArgumentParser(prog="media-index")
    parser.add_argument("--socket", type=Path, default=default_socket_path())
    parser.add_argument("--db", type=Path, default=default_db_path())

    sub = parser.add_subparsers(dest="command", required=True)
    daemon_p = sub.add_parser("daemon", help="Run the Unix socket daemon")
    _add_backend_arguments(daemon_p)
    sub.add_parser("status", help="Query daemon status")

    idx_p = sub.add_parser("index", help="Index multimodal folders in foreground")
    idx_p.add_argument("roots", nargs="+", help="Folder paths to index")
    idx_p.add_argument(
        "--exclude",
        action="append",
        default=None,
        help="Subfolder path to exclude (default: the folder's registered exclusions)",
    )
    idx_p.add_argument("--include-code", action="store_true", help="Opt in to indexing code files")
    idx_p.add_argument("--steps", type=int, default=None)
    idx_p.add_argument("--batch-size", type=int, default=32)
    idx_p.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
    _add_backend_arguments(idx_p)

    enrich_p = sub.add_parser(
        "enrich-audio", help="Add offline Qwen3-Omni sound descriptions to indexed audio windows"
    )
    enrich_p.add_argument("roots", nargs="+", help="Only enrich indexed media under these roots")
    enrich_p.add_argument("--exclude", action="append", help="Subfolder path to exclude")
    enrich_p.add_argument(
        "--max-files", type=_non_negative_int, help="Limit candidate files verified and decoded"
    )
    enrich_p.add_argument("--pool", choices=("mean", "max"), default="mean")
    enrich_p.add_argument(
        "--device",
        choices=("auto", "cpu", "gpu"),
        default="cpu",
        help="Device for re-embedding only (default: CPU). Qwen3-Omni always uses CUDA.",
    )
    enrich_p.add_argument("--qwen3-omni-python", type=Path, help="Isolated vLLM Python executable")
    enrich_p.add_argument(
        "--qwen3-omni-model",
        default="cyankiwi/Qwen3-Omni-30B-A3B-Captioner-AWQ-4bit",
        help="Existing local snapshot directory or already-cached model ID",
    )
    enrich_p.add_argument(
        "--qwen3-omni-batch-size", type=int, default=8, help="Windows per batch (1-16, default: 8)"
    )
    enrich_p.add_argument(
        "--qwen3-omni-startup-timeout-s",
        type=float,
        default=600,
        help="Worker startup timeout in seconds (default: 600)",
    )
    enrich_p.add_argument(
        "--qwen3-omni-timeout-s",
        type=float,
        default=300,
        help="Caption batch timeout in seconds (default: 300)",
    )
    _add_embedding_arguments(enrich_p)

    add_p = sub.add_parser("add-root", help="Register a folder root via daemon")
    add_p.add_argument("root", help="Folder path to register")
    add_p.add_argument("--exclude", action="append", default=[])
    add_p.add_argument("--include-code", action="store_true")
    add_p.add_argument("--deepseek-ocr", action="store_true")

    rm_p = sub.add_parser("remove-root", help="Remove a folder root and its data via daemon")
    rm_p.add_argument("root", help="Folder path to remove")

    sub.add_parser("list-roots", help="List registered folder roots via daemon")

    srch_p = sub.add_parser("search", help="Search indexed content via daemon")
    srch_p.add_argument("query", help="Search query string")
    srch_p.add_argument("--mode", choices=("hybrid", "fts", "semantic"), default="hybrid")
    srch_p.add_argument("--kind", action="append", default=None)
    srch_p.add_argument("--root", action="append", default=None)
    srch_p.add_argument("--limit", type=int, default=20)

    emb_p = sub.add_parser("embed-images", help="Embed ad-hoc image paths via daemon")
    emb_p.add_argument("paths", nargs="+")
    emb_p.add_argument("--pool", choices=("mean", "max"), default="mean")
    emb_p.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")

    args = parser.parse_args(argv)
    if args.command == "enrich-audio":
        old_sigterm = signal.signal(signal.SIGTERM, _interrupt_enrichment)
        try:
            return _enrich_audio(args)
        finally:
            signal.signal(signal.SIGTERM, old_sigterm)
    if args.command in ("daemon", "index"):
        try:
            backend_kind = _resolve_backend_kind(args.backend)
            model_id = _resolve_model_id(args.model)
            peak_vram = _resolve_peak_vram_mib(args.peak_vram_mib)
            asr = _resolve_asr(args.asr)
            captioner = _resolve_captioner(args.audio_captioner)
            sound_captioner = _resolve_sound_captioner(args.audio_sound_captioner)
            idle_unload_s = _resolve_idle_unload_s(args.idle_unload_s)
        except ValueError as exc:
            parser.error(str(exc))

        try:
            store, indexer = _build_runtime(
                args.db,
                backend_kind=backend_kind,
                model_id=model_id,
                peak_vram_mib=peak_vram,
                allow_gpu=not args.cpu_only,
                asr=asr,
                captioner=captioner,
                sound_captioner=sound_captioner,
                idle_unload_s=idle_unload_s,
            )
        except (RuntimeError, ValueError) as exc:
            print(f"media-index: {exc}", file=sys.stderr)
            return 2

        if args.command == "daemon":
            asyncio.run(_run_daemon(args.socket, store, indexer))
            return 0

        try:
            res = asyncio.run(
                indexer.index_folders(
                    args.roots,
                    excludes=args.exclude,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    device=args.device,
                    include_code=args.include_code or None,
                )
            )
            print(json.dumps(res, indent=2))
        finally:
            store.close()
        return 0

    client = MediaIndexClient(args.socket)
    if args.command == "status":
        print(json.dumps(client.status(), indent=2))
        return 0

    if args.command == "add-root":
        res = client.add_root(
            args.root,
            excludes=args.exclude,
            include_code=args.include_code,
            deepseek_ocr=args.deepseek_ocr,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "remove-root":
        print(json.dumps(client.remove_root(args.root), indent=2))
        return 0

    if args.command == "list-roots":
        print(json.dumps(client.list_roots(), indent=2))
        return 0

    if args.command == "search":
        res = client.search(
            args.query,
            kinds=args.kind,
            roots=args.root,
            limit=args.limit,
            mode=args.mode,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "embed-images":
        res = client.embed_images(args.paths, pool=args.pool, persist=False, device=args.device)
        print(json.dumps(res, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
