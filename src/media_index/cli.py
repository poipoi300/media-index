"""Command-line interface for media-index."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import sys
from pathlib import Path

from media_index.audio import (
    AsrBackend,
    AudioCaptioner,
    AudioPipelineOptions,
    FasterWhisperAsrBackend,
)
from media_index.backend import (
    DEFAULT_LAYOUT_MODEL_ID,
    BackendKind,
    create_backend,
)
from media_index.client import MediaIndexClient
from media_index.gpu_manager import GpuResourceManager
from media_index.indexer import MediaIndexer
from media_index.server import MediaIndexServer, default_db_path, default_socket_path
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
    if cleaned == "omnievie":
        return "omnievie"
    if cleaned == "omnievie-hybrid":
        return "omnievie-hybrid"
    raise ValueError(
        f"Invalid backend {raw!r}: expected 'transformers', 'stub', 'omnievie' or "
        "'omnievie-hybrid'."
    )


def _resolve_model_id(cli_value: str | None) -> str | None:
    raw = cli_value if cli_value is not None else os.environ.get("MEDIA_INDEX_MODEL", "")
    cleaned = raw.strip()
    return cleaned or None


def _resolve_audio_device(device_value: str | None, *, allow_gpu: bool) -> str:
    raw = (
        device_value if device_value is not None else os.environ.get("MEDIA_INDEX_AUDIO_DEVICE", "")
    )
    device = raw.strip().lower() or "cpu"
    if device not in ("cpu", "cuda"):
        raise ValueError(f"Invalid audio device {raw!r}: expected 'cpu' or 'cuda'.")
    if device == "cuda" and not allow_gpu:
        raise ValueError("Audio device 'cuda' conflicts with --cpu-only.")
    return device


def _resolve_asr(cli_value: str | None, device: str) -> AsrBackend | None:
    """faster-whisper ASR from ``--asr``/``MEDIA_INDEX_ASR`` (a model size, or ``none``).

    Off by default: GPU audio models are not counted in the embedding backend's VRAM
    admission budget, so enabling them is the operator's call.
    """
    raw = cli_value if cli_value is not None else os.environ.get("MEDIA_INDEX_ASR", "")
    model = raw.strip()
    if not model or model.lower() == "none":
        return None
    compute_type = "float16" if device == "cuda" else "int8"
    return FasterWhisperAsrBackend(model, device=device, compute_type=compute_type)


def _resolve_captioner(cli_value: str | None, device: str) -> AudioCaptioner | None:
    """``--audio-captioner``/``MEDIA_INDEX_AUDIO_CAPTIONER``: ``deterministic`` (default)
    or ``paraspeechclap``, the ``media-index#3`` bakeoff's in-budget winner."""
    raw = cli_value if cli_value is not None else os.environ.get("MEDIA_INDEX_AUDIO_CAPTIONER", "")
    name = raw.strip().lower()
    if not name or name == "deterministic":
        return None
    if name == "paraspeechclap":
        from media_index.audio_captioners import ParaSpeechClapCaptioner

        return ParaSpeechClapCaptioner(device=device)
    raise ValueError(
        f"Invalid audio captioner {raw!r}: expected 'deterministic' or 'paraspeechclap'."
    )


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


def _build_runtime(
    db_path: Path,
    *,
    backend_kind: BackendKind = "transformers",
    model_id: str | None = None,
    peak_vram_mib: int | None = None,
    allow_gpu: bool = True,
    asr: AsrBackend | None = None,
    captioner: AudioCaptioner | None = None,
) -> tuple[MediaIndexStore, MediaIndexer]:
    backend = create_backend(
        backend_kind,
        model_id=model_id,
        peak_vram_mib=peak_vram_mib,
        allow_gpu=allow_gpu,
    )
    store = MediaIndexStore(db_path)
    gpu = GpuResourceManager(
        peak_vram_mib=backend.peak_vram_mib,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: backend.gpu_resident,
        supports_gpu=backend.supports_gpu,
    )
    indexer = MediaIndexer(
        store=store,
        backend=backend,
        gpu=gpu,
        audio_options=AudioPipelineOptions(asr=asr, captioner=captioner),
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


def _add_backend_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backend",
        choices=("transformers", "stub", "omnievie", "omnievie-hybrid"),
        default=None,
        help="Embedding backend (default: MEDIA_INDEX_BACKEND or 'transformers')",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Hugging Face model ID for transformers backend (default: {DEFAULT_LAYOUT_MODEL_ID})",
    )
    parser.add_argument(
        "--peak-vram-mib",
        type=_non_negative_int,
        default=None,
        help="Override calibrated peak GPU VRAM budget in MiB for NVML self-admission",
    )
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Disable CUDA and run the layout backend strictly on CPU",
    )
    parser.add_argument(
        "--asr",
        default=None,
        help="faster-whisper model for audio transcripts, e.g. 'small' or 'large-v3' "
        "(default: MEDIA_INDEX_ASR or 'none')",
    )
    parser.add_argument(
        "--audio-captioner",
        choices=("deterministic", "paraspeechclap"),
        default=None,
        help="Audio window captioner (default: MEDIA_INDEX_AUDIO_CAPTIONER or 'deterministic')",
    )
    parser.add_argument(
        "--audio-device",
        choices=("cpu", "cuda"),
        default=None,
        help="Device for ASR and the neural captioner; ASR runs int8 on cpu, float16 on cuda "
        "(default: MEDIA_INDEX_AUDIO_DEVICE or cpu)",
    )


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
    idx_p.add_argument("--exclude", action="append", default=[], help="Subfolder path to exclude")
    idx_p.add_argument("--include-code", action="store_true", help="Opt in to indexing code files")
    idx_p.add_argument("--steps", type=int, default=None)
    idx_p.add_argument("--batch-size", type=int, default=32)
    idx_p.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
    _add_backend_arguments(idx_p)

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
    if args.command in ("daemon", "index"):
        try:
            backend_kind = _resolve_backend_kind(args.backend)
            model_id = _resolve_model_id(args.model)
            peak_vram = _resolve_peak_vram_mib(args.peak_vram_mib)
            audio_device = _resolve_audio_device(args.audio_device, allow_gpu=not args.cpu_only)
            asr = _resolve_asr(args.asr, audio_device)
            captioner = _resolve_captioner(args.audio_captioner, audio_device)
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
