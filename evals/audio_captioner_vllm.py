"""Qwen3-Omni-30B-A3B-Captioner (AWQ W4A16) captions for the ``media-index#3`` bakeoff.

Runs in its own venv because vLLM pins torch/transformers (``vllm==0.34.0`` with torch 2.14,
transformers 5.22): transformers alone would dequantize the int4 MoE experts to ~60 GB. The
captioner takes audio only (no text prompt) and uses its shipped sampling settings with a
fixed seed. Writes ``captions-qwen3-omni-captioner.jsonl`` in the same format as
``audio_bakeoff.py caption``; each batch is appended as it finishes, so reruns resume.

    ~/.cache/media-index/venvs/vllm-audio/bin/python evals/audio_captioner_vllm.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from audio_bakeoff import RUNS, SEED, JsonlSink, decode, load_dataset

MODEL = "cyankiwi/Qwen3-Omni-30B-A3B-Captioner-AWQ-4bit"
NAME = "qwen3-omni-captioner"


class GpuMemoryPoller:
    """Peak device memory in use (nvidia-smi), since vLLM's engine runs in another process."""

    def __init__(self, interval_s: float = 0.5) -> None:
        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(interval_s,), daemon=True)

    def _used(self) -> int:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        return int(out.splitlines()[0]) if out else 0

    def _run(self, interval_s: float) -> None:
        while not self._stop.wait(interval_s):
            self.peak = max(self.peak, self._used())

    def __enter__(self) -> GpuMemoryPoller:
        self.baseline = self._used()
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args(argv)

    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    data = load_dataset()
    clips = data["attributes"] + data["clotho"]
    sink = JsonlSink(RUNS / f"captions-{NAME}.jsonl")
    todo = [c for c in clips if c["id"] not in sink.done]
    if not todo:
        print(f"[{NAME}] all {len(clips)} clips captioned")
        return 0
    stats_path = RUNS / f"stats-{NAME}.json"
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {"runs": []}
    with GpuMemoryPoller() as mem:
        t0 = time.perf_counter()
        llm = LLM(
            model=MODEL,
            max_model_len=4096,
            max_num_seqs=args.batch,
            gpu_memory_utilization=args.gpu_memory_utilization,
            seed=SEED,
            limit_mm_per_prompt={"audio": 1, "image": 0, "video": 0},
        )
        processor = AutoProcessor.from_pretrained(MODEL)
        prompt = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "audio", "audio": "clip.wav"}]}],
            add_generation_prompt=True,
            tokenize=False,
        )
        params = SamplingParams(
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            repetition_penalty=1.0,
            max_tokens=args.max_tokens,
            seed=SEED,
        )
        run: dict[str, Any] = {
            "load_seconds": round(time.perf_counter() - t0, 2),
            "clips": 0,
            "audio_seconds": {},
            "compute_seconds": {},
            "errors": [],
            "prompt": prompt,
            "batch": args.batch,
            "gpu_memory_utilization": args.gpu_memory_utilization,
        }
        for ds in sorted({c["dataset"] for c in todo}):
            group = [c for c in todo if c["dataset"] == ds]
            for start in range(0, len(group), args.batch):
                batch = group[start : start + args.batch]
                wavs = [decode(c["path"]) for c in batch]
                t = time.perf_counter()
                outs = llm.generate(
                    [{"prompt": prompt, "multi_modal_data": {"audio": (w, 16000)}} for w in wavs],
                    params,
                    use_tqdm=False,
                )
                dt = time.perf_counter() - t
                audio = sum(w.size for w in wavs) / 16000
                run["audio_seconds"][ds] = run["audio_seconds"].get(ds, 0.0) + audio
                run["compute_seconds"][ds] = run["compute_seconds"].get(ds, 0.0) + dt
                for c, w, o in zip(batch, wavs, outs, strict=True):
                    sink.write(
                        {
                            "id": c["id"],
                            "seconds": round(dt * w.size / 16000 / audio, 4),
                            "caption": o.outputs[0].text.strip(),
                            "new_tokens": len(o.outputs[0].token_ids),
                        }
                    )
                    run["clips"] += 1
                print(f"[{NAME}] {len(sink.done)}/{len(clips)}", flush=True)
    run["peak_vram_mib"] = mem.peak - mem.baseline
    run["device_memory_peak_mib"] = mem.peak
    stats["runs"].append(run)
    stats_path.write_text(json.dumps(stats, indent=1), encoding="utf-8")
    sink.close()
    print(f"[{NAME}] done {run['clips']} clips, peak {run['peak_vram_mib']} MiB over baseline")
    return 0


if __name__ == "__main__":
    sys.exit(main())
