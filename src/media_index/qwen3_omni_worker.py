"""Standalone vLLM worker for Qwen3-Omni-30B-A3B-Captioner AWQ (``media-index#39``).

Executed directly by path inside the isolated ``vllm-audio`` Python environment so the
main ``media-index[gpu]`` environment never imports vLLM and the ``vllm-audio`` venv
requires no extra package installations.

Protocol:
    - Commands arrive as newline-delimited JSON on ``stdin``.
    - Responses are written as newline-delimited JSON strictly to ``--reply-fd``
      (a private inherited ``os.pipe()`` descriptor), keeping noisy vLLM/CUDA stdout
      and stderr logs completely separate from protocol framing.
    - vLLM uses its in-process API, with engine communication local to this host.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import signal
import sys
import threading
import time
from contextlib import suppress
from typing import Any


def _write_reply(reply_fd: int, payload: dict[str, Any]) -> None:
    data = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
    view = memoryview(data)
    written = 0
    while written < len(view):
        written += os.write(reply_fd, view[written:])


def _start_parent_death_watcher(initial_ppid: int) -> None:
    """Terminate the worker process group if the parent exits abruptly (e.g. SIGKILL)."""

    def _watch() -> None:
        while True:
            time.sleep(0.5)
            if os.getppid() != initial_ppid:
                try:
                    os.killpg(0, signal.SIGKILL)
                except OSError:
                    os._exit(1)

    thread = threading.Thread(target=_watch, name="mi-qwen3-ppid-watch", daemon=True)
    thread.start()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Isolated Qwen3-Omni vLLM audio captioner worker")
    parser.add_argument("--reply-fd", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--parent-pid", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20261204)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    reply_fd = int(args.reply_fd)
    # Prevent vLLM's spawned EngineCore children from inheriting the reply pipe write end,
    # so parent EOF detection never hangs if the worker leader dies unexpectedly.
    os.set_inheritable(reply_fd, False)

    # Set offline and telemetry-off env vars BEFORE importing huggingface_hub/transformers/vllm,
    # because huggingface_hub.constants.HF_HUB_OFFLINE is evaluated at module import time.
    os.environ["VLLM_NO_USAGE_STATS"] = "1"
    os.environ["VLLM_DO_NOT_TRACK"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if os.getpgrp() != os.getpid() or os.getppid() != args.parent_pid:
        return 1
    _start_parent_death_watcher(args.parent_pid)

    try:
        import numpy as np
        from transformers import AutoProcessor  # type: ignore[import-not-found]
        from vllm import LLM, SamplingParams  # type: ignore[import-not-found]

        # Load processor before vLLM engine so missing tokenizer/preprocessor files fail fast.
        processor = AutoProcessor.from_pretrained(
            args.model,
            local_files_only=True,
        )
        prompt = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "audio", "audio": "clip.wav"}]}],
            add_generation_prompt=True,
            tokenize=False,
        )
        llm = LLM(
            model=args.model,
            max_model_len=max(512, int(args.max_model_len)),
            max_num_seqs=max(1, int(args.batch_size)),
            gpu_memory_utilization=float(args.gpu_memory_utilization),
            seed=int(args.seed),
            limit_mm_per_prompt={"audio": 1, "image": 0, "video": 0},
        )
        params = SamplingParams(
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            repetition_penalty=1.0,
            max_tokens=max(1, int(args.max_tokens)),
            seed=int(args.seed),
        )
    except Exception as exc:
        with suppress(OSError):
            _write_reply(reply_fd, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return 1

    try:
        _write_reply(reply_fd, {"ok": True, "ready": True})
        for line in sys.stdin:
            try:
                paths = json.loads(line)["audio_paths"]
                inputs = [
                    {
                        "prompt": prompt,
                        "multi_modal_data": {"audio": (np.load(path, allow_pickle=False), 16000)},
                    }
                    for path in paths
                ]
                outputs = llm.generate(inputs, params, use_tqdm=False)
                captions = [output.outputs[0].text.strip() for output in outputs]
            except Exception as exc:
                _write_reply(reply_fd, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
                return 1
            _write_reply(reply_fd, {"ok": True, "captions": captions})
    except BrokenPipeError:
        return 1
    finally:
        del llm
        gc.collect()
        os.close(reply_fd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
