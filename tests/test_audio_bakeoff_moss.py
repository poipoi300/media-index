"""Offline tests for the #40 MOSS-Audio sinusoidal position fix in ``evals/audio_bakeoff.py``."""

from __future__ import annotations

import ast
import json
import math
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "evals"))
import audio_bakeoff  # type: ignore[import-not-found]  # noqa: E402
from audio_bakeoff import (  # noqa: E402
    MOSS_LOADER_VERSION,
    MossCaptioner,
    _read_caption_rows,
    _reconcile_retrieval_cache,
    _system_captions_digest,
    attribute_scores,
    caption_clips,
    clotho_manifest,
    report,
    verify_moss_sinusoidal_positions,
)

# --------------------------------------------------------------------------- no-torch guards


def test_audio_bakeoff_moss_captioner_uses_vendored_model_without_remote_code() -> None:
    """``MossCaptioner`` must use the vendored model, never ``MOSS_SRC`` or remote code."""
    bakeoff_path = _REPO / "evals" / "audio_bakeoff.py"
    source = bakeoff_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    # Nowhere in audio_bakeoff.py may trust_remote_code=True appear.
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "trust_remote_code":
            assert isinstance(node.value, ast.Constant) and node.value.value is False

    moss_cls = next(
        (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MossCaptioner"),
        None,
    )
    assert moss_cls is not None

    imported_modules: set[str] = set()
    used_names: set[str] = set()
    for node in ast.walk(moss_cls):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)
        elif isinstance(node, ast.Name):
            used_names.add(node.id)

    assert "media_index.vendor.moss_audio" in imported_modules
    assert "src.modeling_moss_audio" not in imported_modules
    assert "src.processing_moss_audio" not in imported_modules
    assert "MOSS_SRC" not in used_names
    assert "snapshot_download" not in used_names


def test_moss_captioner_load_contract_without_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify vendored load kwargs, trust_remote_code=False, and mel_sr / verification guards."""
    model_calls: list[dict[str, Any]] = []
    proc_calls: list[dict[str, Any]] = []
    verified_models: list[Any] = []

    class _FakeMelConfig:
        def __init__(self, *, mel_dtype: str) -> None:
            self.mel_dtype = mel_dtype

    class _FakeModel:
        def eval(self) -> _FakeModel:
            return self

    class _FakeModelCls:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> _FakeModel:
            model_calls.append({"model_id": model_id, **kwargs})
            return _FakeModel()

    class _FakeProcCls:
        mel_sr = 16000

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> SimpleNamespace:
            proc_calls.append({"model_id": model_id, **kwargs})
            return SimpleNamespace(
                config=SimpleNamespace(mel_sr=cls.mel_sr, mel_dtype=kwargs["mel_config"].mel_dtype)
            )

    fake_torch = SimpleNamespace(bfloat16="bf16", float32="fp32")
    fake_vendor = ModuleType("media_index.vendor.moss_audio")
    fake_vendor.MelConfig = _FakeMelConfig  # type: ignore[attr-defined]
    fake_vendor.MossAudioModel = _FakeModelCls  # type: ignore[attr-defined]
    fake_vendor.MossAudioProcessor = _FakeProcCls  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "media_index.vendor.moss_audio", fake_vendor)
    monkeypatch.setattr(
        audio_bakeoff,
        "verify_moss_sinusoidal_positions",
        lambda model: verified_models.append(model),
    )

    cap = MossCaptioner("8B", device="cpu", local_files_only=True)
    cap.load()
    assert cap.name == "moss-8b"
    assert model_calls[-1] == {
        "model_id": "OpenMOSS-Team/MOSS-Audio-8B-Instruct",
        "trust_remote_code": False,
        "dtype": "bf16",
        "device_map": "cpu",
        "local_files_only": True,
    }
    assert proc_calls[-1]["model_id"] == "OpenMOSS-Team/MOSS-Audio-8B-Instruct"
    assert proc_calls[-1]["enable_time_marker"] is True
    assert proc_calls[-1]["local_files_only"] is True
    assert proc_calls[-1]["mel_config"].mel_dtype == "bf16"
    assert verified_models == [cap.model]

    _FakeProcCls.mel_sr = 24000
    with pytest.raises(RuntimeError, match="unexpected MOSS sample rate 24000"):
        MossCaptioner("4B", device="cpu", dtype="fp32", local_files_only=True).load()


def test_caption_clips_refuses_legacy_moss_caches_and_preserves_non_moss_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Legacy pre-#40 MOSS caches/stats are refused read-only; fixed & non-MOSS caches resume."""
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(audio_bakeoff, "RUNS", tmp_path)
    dataset = {
        "attributes": [{"id": "crema-d:1", "dataset": "crema-d", "path": "a.wav"}],
        "clotho": [{"id": "clotho:2", "dataset": "clotho", "path": "b.wav"}],
    }
    monkeypatch.setattr(audio_bakeoff, "load_dataset", lambda: dataset)
    monkeypatch.setattr(audio_bakeoff, "decode", lambda _p: np.zeros(16000, dtype=np.float32))

    load_called: list[str] = []

    class _StubCap:
        def __init__(self, name: str) -> None:
            self.name = name

        def load(self) -> None:
            load_called.append(self.name)

        def caption(self, _wav: np.ndarray) -> dict[str, Any]:
            if self.name.startswith("moss-"):
                return {"caption": "fixed bell", "new_tokens": 2, "loader": MOSS_LOADER_VERSION}
            return {"caption": "det caption"}

    monkeypatch.setattr(audio_bakeoff, "make_captioner", _StubCap)

    # 1. Complete (2/2) read-only legacy MOSS cache -> refuse with RuntimeError (not PermissionError
    #    or early return) and keep legacy file untouched.
    legacy_path = tmp_path / "captions-moss-4b.jsonl"
    legacy_content = (
        json.dumps({"id": "crema-d:1", "seconds": 1.0, "caption": "stale1"})
        + "\n"
        + json.dumps({"id": "clotho:2", "seconds": 1.0, "caption": "stale2"})
        + "\n"
    )
    legacy_path.write_text(legacy_content, encoding="utf-8")
    os.chmod(legacy_path, 0o444)
    try:
        with pytest.raises(RuntimeError, match=r"stats-moss-4b\.json"):
            caption_clips("moss-4b")
        assert load_called == []
        assert legacy_path.read_text(encoding="utf-8") == legacy_content
    finally:
        os.chmod(legacy_path, 0o644)

    # 2. Earlier legacy row shadowed by a later fixed row for the same clip ID is still rejected.
    mixed_content = (
        json.dumps({"id": "crema-d:1", "seconds": 1.0, "caption": "stale"})
        + "\n"
        + json.dumps(
            {
                "id": "crema-d:1",
                "seconds": 0.5,
                "caption": "fixed",
                "loader": MOSS_LOADER_VERSION,
            }
        )
        + "\n"
    )
    legacy_path.write_text(mixed_content, encoding="utf-8")
    with pytest.raises(RuntimeError, match="Refusing to reuse or append"):
        caption_clips("moss-4b")
    assert load_called == []

    # 3. Legacy stats-moss-4b.json alone (after captions file is archived) is also refused.
    legacy_path.unlink()
    legacy_stats_path = tmp_path / "stats-moss-4b.json"
    legacy_stats = {"runs": [{"clips": 732, "audio_seconds": {}, "compute_seconds": {}}]}
    legacy_stats_path.write_text(json.dumps(legacy_stats), encoding="utf-8")
    with pytest.raises(RuntimeError, match=r"captions-moss-4b\.jsonl"):
        caption_clips("moss-4b")
    assert load_called == []
    assert not legacy_path.exists()

    # 4. Fixed-loader partial cache resumes cleanly and stamps loader into stats-moss-8b.json.
    fixed_path = tmp_path / "captions-moss-8b.jsonl"
    fixed_row = {
        "id": "crema-d:1",
        "seconds": 0.5,
        "caption": "already fixed",
        "new_tokens": 2,
        "loader": MOSS_LOADER_VERSION,
    }
    fixed_path.write_text(json.dumps(fixed_row) + "\n", encoding="utf-8")
    caption_clips("moss-8b")
    assert load_called == ["moss-8b"]
    rows = [json.loads(line) for line in fixed_path.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == ["crema-d:1", "clotho:2"]
    assert all(r["loader"] == MOSS_LOADER_VERSION for r in rows)
    stats_8b = json.loads((tmp_path / "stats-moss-8b.json").read_text(encoding="utf-8"))
    assert len(stats_8b["runs"]) == 1
    assert stats_8b["runs"][0]["loader"] == MOSS_LOADER_VERSION

    # 5. Non-MOSS captioner with untagged cached rows resumes and completes normally.
    det_path = tmp_path / "captions-deterministic.jsonl"
    det_path.write_text(
        json.dumps({"id": "crema-d:1", "seconds": 0.1, "caption": "existing det"}) + "\n",
        encoding="utf-8",
    )
    caption_clips("deterministic")
    assert load_called == ["moss-8b", "deterministic"]
    det_rows = [json.loads(line) for line in det_path.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in det_rows] == ["crema-d:1", "clotho:2"]


def test_retrieval_and_report_cache_provenance_and_pruning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``retrieval()``, ``attribute_scores()``, and ``report()`` block legacy/stale MOSS caches."""
    monkeypatch.setattr(audio_bakeoff, "RUNS", tmp_path)
    clips = [
        {"id": "clotho:1", "query": "bell ringing"},
        {"id": "clotho:2", "query": "rain falling"},
    ]
    data: dict[str, Any] = {
        "name": "tiny-bakeoff",
        "attributes": [
            {"id": "crema-d:1", "dataset": "crema-d", "gender": "female", "emotion": "happy"},
            {"id": "ravdess:1", "dataset": "ravdess", "gender": "male", "emotion": "calm"},
        ],
        "clotho": clips,
        "asr": [],
    }
    monkeypatch.setattr(audio_bakeoff, "load_dataset", lambda: data)

    # 1. _reconcile_retrieval_cache prunes orphaned omnievie+* keys while keeping ovis-native-audio.
    digests_v1 = {
        "omnievie+moss-4b": _system_captions_digest(
            clips, {"clotho:1": "bell v1", "clotho:2": "rain v1"}
        ),
        "omnievie+paraspeechclap": _system_captions_digest(
            clips, {"clotho:1": "clap a", "clotho:2": "clap b"}
        ),
    }
    cached: dict[str, Any] = {
        "omnievie+moss-4b": {"ranks": [1, 2]},  # legacy entry without captions_sha256
        "omnievie+moss-8b": {"ranks": [2, 1], "captions_sha256": "orphaned"},
        "omnievie+paraspeechclap": {
            "ranks": [1, 1],
            "captions_sha256": digests_v1["omnievie+paraspeechclap"],
        },
        "ovis-native-audio": {"ranks": [1, 2]},
    }
    todo, pruned = _reconcile_retrieval_cache(digests_v1, cached)
    assert pruned is True
    assert "omnievie+moss-8b" not in cached
    assert "ovis-native-audio" in cached
    assert todo == ["omnievie+moss-4b"]

    # Matching digests reuse cached ranks without recomputing.
    cached["omnievie+moss-4b"] = {
        "ranks": [1, 2],
        "captions_sha256": digests_v1["omnievie+moss-4b"],
    }
    todo_fresh, pruned_fresh = _reconcile_retrieval_cache(digests_v1, cached)
    assert todo_fresh == []
    assert pruned_fresh is False

    # Updating captions invalidates only that system.
    digests_v2 = {
        **digests_v1,
        "omnievie+moss-4b": _system_captions_digest(
            clips, {"clotho:1": "bell fixed", "clotho:2": "rain fixed"}
        ),
    }
    todo_v2, pruned_v2 = _reconcile_retrieval_cache(digests_v2, cached)
    assert todo_v2 == ["omnievie+moss-4b"]
    assert pruned_v2 is False

    # 2. retrieval() itself refuses legacy MOSS captions before touching OmniEVIE4BBackend,
    #    and prunes orphaned omnievie+moss-* entries from clotho-retrieval.json when saved.
    fake_bakeoff_enc = ModuleType("bakeoff_encoders")
    fake_bakeoff_enc.OvisOmniEncoder = object  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "bakeoff_encoders", fake_bakeoff_enc)
    monkeypatch.setattr(audio_bakeoff, "decode", lambda _p: np.zeros(16000, dtype=np.float32))
    data["clotho"] = [
        {"id": "clotho:1", "path": "c1.wav", "query": "bell ringing"},
        {"id": "clotho:2", "path": "c2.wav", "query": "rain falling"},
    ]
    moss_caps = tmp_path / "captions-moss-4b.jsonl"
    moss_caps.write_text(
        json.dumps({"id": "crema-d:1", "caption": "A happy female voice."}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Refusing to reuse"):
        audio_bakeoff.retrieval(gdn_kernel="fla")
    with pytest.raises(RuntimeError, match="Refusing to reuse"):
        attribute_scores("moss-4b", data)
    with pytest.raises(RuntimeError, match="Refusing to reuse"):
        _read_caption_rows("moss-4b", moss_caps)

    # Archiving moss-4b and running retrieval() prunes orphaned omnievie+moss-8b on disk.
    moss_caps.unlink()
    ret_path = tmp_path / "clotho-retrieval.json"
    ret_path.write_text(
        json.dumps(
            {
                "manifest": clotho_manifest(data),
                "systems": {
                    "omnievie+moss-8b": {"ranks": [1, 2], "captions_sha256": "orphaned"},
                    "ovis-native-audio": {"ranks": [1, 2]},
                },
            }
        ),
        encoding="utf-8",
    )
    audio_bakeoff.retrieval(gdn_kernel="fla")
    saved_ret = json.loads(ret_path.read_text(encoding="utf-8"))
    assert list(saved_ret["systems"]) == ["ovis-native-audio"]

    # 3. report() rejects legacy stats-moss-4b.json even when captions are fixed.
    fixed_moss_rows = [
        {"id": "crema-d:1", "caption": "A happy female voice.", "loader": MOSS_LOADER_VERSION},
        {"id": "ravdess:1", "caption": "A calm male voice.", "loader": MOSS_LOADER_VERSION},
        {"id": "clotho:1", "caption": "bell fixed", "loader": MOSS_LOADER_VERSION},
        {"id": "clotho:2", "caption": "rain fixed", "loader": MOSS_LOADER_VERSION},
    ]
    moss_caps.write_text("\n".join(json.dumps(r) for r in fixed_moss_rows) + "\n", encoding="utf-8")
    stats_path = tmp_path / "stats-moss-4b.json"
    stats_path.write_text(
        json.dumps(
            {
                "runs": [
                    {
                        "audio_seconds": {"clotho": 10.0},
                        "compute_seconds": {"clotho": 1.0},
                        "errors": [],
                        "peak_vram_mib": 100.0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match=r"stats-moss-4b\.json"):
        report(tmp_path / "out")

    # 4. With valid stats, report() omits stale clotho-retrieval.json entries and keeps valid ones.
    stats_path.write_text(
        json.dumps(
            {
                "runs": [
                    {
                        "loader": MOSS_LOADER_VERSION,
                        "audio_seconds": {"clotho": 10.0},
                        "compute_seconds": {"clotho": 1.0},
                        "errors": [],
                        "peak_vram_mib": 100.0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    retrieval_payload = {
        "manifest": clotho_manifest(data),
        "systems": {
            "omnievie+moss-4b": {"ranks": [2, 2], "captions_sha256": "stale-digest"},
            "omnievie+moss-8b": {"ranks": [1, 1], "captions_sha256": "orphaned-digest"},
            "ovis-native-audio": {"ranks": [1, 2]},
        },
    }
    (tmp_path / "clotho-retrieval.json").write_text(json.dumps(retrieval_payload), encoding="utf-8")
    report(tmp_path / "out")
    rep = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert "moss-4b" in rep["captioners"]
    assert "omnievie+moss-4b" not in rep["clotho"]
    assert "omnievie+moss-8b" not in rep["clotho"]
    assert "ovis-native-audio" in rep["clotho"]
    stdout = capsys.readouterr().out
    assert "omnievie+moss-4b: cached Clotho ranks are stale" in stdout


# --------------------------------------------------------------------------- torch/transformers>=5


def _write_minimal_qwen2_tokenizer(dest: Path) -> None:
    """Write a self-contained offline Qwen2 byte-BPE tokenizer into ``dest``."""
    vocab: dict[str, int] = {f"<pad_{i}>": i for i in range(15)}
    for d in range(10):
        vocab[str(d)] = 15 + d
    idx = 25
    for cp in range(33, 127):
        ch = chr(cp)
        if ch not in vocab:
            vocab[ch] = idx
            idx += 1
    vocab["\u0120"] = idx
    idx += 1
    vocab["\u010a"] = idx
    idx += 1
    for tok in ("<|im_start|>", "<|im_end|>", "<|endoftext|>"):
        vocab[tok] = idx
        idx += 1
    (dest / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (dest / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    (dest / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "Qwen2Tokenizer",
                "eos_token": "<|im_end|>",
                "pad_token": "<|endoftext|>",
                "additional_special_tokens": ["<|im_start|>", "<|im_end|>", "<|endoftext|>"],
            }
        ),
        encoding="utf-8",
    )


def _analytical_sinusoids(seq_len: int, embedding_dim: int, torch_mod: Any) -> tuple[Any, Any]:
    half_dim = embedding_dim // 2
    log_inc = math.log(10000.0) / (half_dim - 1)
    inv_timescales = torch_mod.exp(-log_inc * torch_mod.arange(half_dim, dtype=torch_mod.float32))
    scaled_time = torch_mod.arange(seq_len, dtype=torch_mod.float32).unsqueeze(
        1
    ) * inv_timescales.unsqueeze(0)
    pos = torch_mod.cat([torch_mod.sin(scaled_time), torch_mod.cos(scaled_time)], dim=1).unsqueeze(
        0
    )
    return inv_timescales, pos


def test_reproduce_transformers5_persistent_false_buffer_corruption_and_guard(
    tmp_path: Path,
) -> None:
    """Offline CPU-only repro of upstream ``persistent=False`` ``inv_timescales`` under tf>=5."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    major = int(str(transformers.__version__).split(".", 1)[0])
    if major < 5:
        pytest.skip(f"requires transformers >= 5.0, got {transformers.__version__}")

    nn_module: Any = torch.nn.Module
    pretrained_config: Any = transformers.PretrainedConfig
    pretrained_model: Any = transformers.PreTrainedModel

    class _UpstreamSinusoids(nn_module):  # type: ignore[misc]
        """Exact upstream SinusoidsPositionEmbedding with persistent=False buffer."""

        def __init__(self, num_positions: int, embedding_dim: int) -> None:
            super().__init__()
            del num_positions
            max_timescale = 10000.0
            log_timescale_increment = math.log(max_timescale) / (embedding_dim // 2 - 1)
            inv_timescales = torch.exp(
                -log_timescale_increment * torch.arange(embedding_dim // 2).float()
            )
            self.register_buffer("inv_timescales", inv_timescales, persistent=False)

        def forward(self, seq_len: int, device: Any) -> Any:
            scaled_time = torch.arange(
                seq_len, device=device, dtype=self.inv_timescales.dtype
            ).unsqueeze(1) * self.inv_timescales.unsqueeze(0)
            return torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1).unsqueeze(0)

    class _TinyCfg(pretrained_config):  # type: ignore[misc]
        model_type = "tiny_moss_repro"

        def __init__(self, d_model: int = 16, **kwargs: Any) -> None:
            self.d_model = d_model
            super().__init__(**kwargs)

    class _TinyUpstreamEncoder(nn_module):  # type: ignore[misc]
        def __init__(self, d_model: int) -> None:
            super().__init__()
            self.config = SimpleNamespace(d_model=d_model)
            self.embed_positions = _UpstreamSinusoids(64, d_model)

    class _TinyUpstreamModel(pretrained_model):  # type: ignore[misc]
        config_class = _TinyCfg

        def __init__(self, config: Any) -> None:
            super().__init__(config)
            self.audio_encoder = _TinyUpstreamEncoder(config.d_model)
            self.proj = torch.nn.Linear(config.d_model, config.d_model)
            self.post_init()

    torch.manual_seed(0)
    orig = _TinyUpstreamModel(_TinyCfg(d_model=16)).eval()
    expected_inv, expected_pos = _analytical_sinusoids(4, 16, torch)

    # Pre-save upstream buffer matches analytical formula and passes the guard.
    assert torch.equal(orig.audio_encoder.embed_positions.inv_timescales, expected_inv)
    assert torch.equal(orig.audio_encoder.embed_positions(4, torch.device("cpu")), expected_pos)
    verify_moss_sinusoidal_positions(orig)

    ckpt_dir = tmp_path / "upstream_repro"
    orig.save_pretrained(str(ckpt_dir))

    # Reload via transformers 5 meta-device path: persistent=False buffer is uninitialized.
    reloaded = _TinyUpstreamModel.from_pretrained(
        str(ckpt_dir), device_map="cpu", dtype=torch.bfloat16
    ).eval()
    reloaded_inv = reloaded.audio_encoder.embed_positions.inv_timescales
    assert not torch.allclose(reloaded_inv.to(torch.float32), expected_inv, atol=1e-5)
    with pytest.raises(RuntimeError, match="inv_timescales"):
        verify_moss_sinusoidal_positions(reloaded)

    # Explicit zero, NaN, Inf, and drifted buffers are all rejected by the guard.
    for bad_values in (
        torch.zeros_like(expected_inv),
        torch.full_like(expected_inv, float("nan")),
        torch.full_like(expected_inv, float("inf")),
        expected_inv * 0.5,
    ):
        reloaded.audio_encoder.embed_positions.inv_timescales.copy_(bad_values)
        with pytest.raises(RuntimeError, match="inv_timescales"):
            verify_moss_sinusoidal_positions(reloaded)

    # Meta-device inv_timescales raises RuntimeError (not NotImplementedError).
    reloaded.audio_encoder.embed_positions._buffers["inv_timescales"] = torch.empty(
        8, device="meta"
    )
    with pytest.raises(RuntimeError, match="expected cpu"):
        verify_moss_sinusoidal_positions(reloaded)


def test_verify_moss_sinusoidal_positions_rejects_broken_bufferless_models() -> None:
    """Bufferless ``embed_positions`` failures (vendored path) are caught explicitly."""
    torch = pytest.importorskip("torch")
    nn_module: Any = torch.nn.Module

    class _BufferlessModel(nn_module):  # type: ignore[misc]
        def __init__(self, embed_fn: Any, *, d_model: int = 16, device: str = "cpu") -> None:
            super().__init__()
            self.audio_encoder = torch.nn.Module()
            self.audio_encoder.config = SimpleNamespace(d_model=d_model)
            self.audio_encoder.weight = torch.nn.Parameter(torch.ones(1, device=device))
            if embed_fn is not None:
                pe = torch.nn.Module()
                pe.forward = embed_fn
                self.audio_encoder.embed_positions = pe

    # Missing embed_positions
    with pytest.raises(RuntimeError, match=r"missing audio_encoder\.embed_positions"):
        verify_moss_sinusoidal_positions(_BufferlessModel(None))

    # Meta device encoder
    with pytest.raises(RuntimeError, match="meta device"):
        verify_moss_sinusoidal_positions(
            _BufferlessModel(lambda n, d: torch.zeros(1, n, 16, device=d), device="meta")
        )

    # All-zero output
    with pytest.raises(RuntimeError, match="all zero"):
        verify_moss_sinusoidal_positions(
            _BufferlessModel(lambda n, d: torch.zeros(1, n, 16, device=d))
        )

    # NaN and Inf outputs
    for bad_val in (float("nan"), float("inf")):
        with pytest.raises(RuntimeError, match="NaN or Inf"):
            verify_moss_sinusoidal_positions(
                _BufferlessModel(lambda n, d, v=bad_val: torch.full((1, n, 16), v, device=d))
            )

    # Wrong shape / d_model mismatch
    with pytest.raises(RuntimeError, match="unexpected MOSS positional embedding shape"):
        verify_moss_sinusoidal_positions(
            _BufferlessModel(lambda n, d: torch.ones(1, n, 12, device=d), d_model=16)
        )

    # Zeroed-frequency sinusoid ([sin(0)=0, cos(0)=1] for every position -> nonzero, finite, wrong)
    zero_freq_pos = torch.cat([torch.zeros(4, 8), torch.ones(4, 8)], dim=1).unsqueeze(0)
    with pytest.raises(RuntimeError, match="diverge from analytical sinusoids"):
        verify_moss_sinusoidal_positions(_BufferlessModel(lambda _n, d: zero_freq_pos.to(device=d)))


@pytest.mark.parametrize(
    ("size", "hidden_size", "dtype_name"),
    [
        ("4B", 8, "bfloat16"),
        ("4B", 8, "float32"),
        ("8B", 16, "bfloat16"),
    ],
)
def test_moss_captioner_vendored_load_analytical_parity_and_caption_cpu(
    tmp_path: Path, size: str, hidden_size: int, dtype_name: str
) -> None:
    """Offline CPU-only proof of ``MossCaptioner.load()`` and ``caption()`` under tf>=5."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from media_index.vendor.moss_audio import (
        MossAudioConfig,
        MossAudioEncoderConfig,
        MossAudioModel,
    )

    target_dtype = getattr(torch, dtype_name)
    d_model = 16
    audio_cfg = MossAudioEncoderConfig(
        d_model=d_model,
        output_dim=d_model,
        num_mel_bins=128,
        encoder_layers=1,
        encoder_attention_heads=2,
        encoder_ffn_dim=32,
        downsample_hidden_size=4,
        max_source_positions=64,
        deepstack_encoder_layer_indexes=[0],
        n_window=16,
        conv_chunksize=4,
    )
    lang_cfg = transformers.Qwen3Config(
        vocab_size=151680,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=hidden_size // 2,
        max_position_embeddings=256,
    )
    cfg = MossAudioConfig(
        audio_config=audio_cfg,
        language_config=lang_cfg,
        adapter_hidden_size=16,
        deepstack_num_inject_layers=1,
    )

    torch.manual_seed(42)
    orig = MossAudioModel(cfg).to(target_dtype).eval()
    ckpt_dir = tmp_path / f"moss_{size}_{dtype_name}"
    orig.save_pretrained(str(ckpt_dir))
    _write_minimal_qwen2_tokenizer(ckpt_dir)

    cap = MossCaptioner(
        size,
        model_id=str(ckpt_dir),
        device="cpu",
        dtype=target_dtype,
        local_files_only=True,
        max_new_tokens=2,
    )
    cap.load()

    # 1. No persistent=False inv_timescales buffer on vendored SinusoidsPositionEmbedding.
    pe = cap.model.audio_encoder.embed_positions
    assert "inv_timescales" not in pe._buffers

    # 2. Compare against already-valid analytical sinusoidal formula (before vs after reload).
    seq_len = 7
    expected_inv, expected_pos = _analytical_sinusoids(seq_len, d_model, torch)
    pos_before = orig.audio_encoder.embed_positions(seq_len, torch.device("cpu"))
    pos_after = pe(seq_len, torch.device("cpu"))

    assert pos_after.shape == (1, seq_len, d_model)
    assert pos_after.device == torch.device("cpu")
    assert pos_after.dtype == torch.float32
    assert torch.isfinite(pos_after).all()
    assert float(pos_after.abs().max().item()) == pytest.approx(1.0, abs=1e-6)
    assert float((pos_before - expected_pos).abs().max().item()) == 0.0
    assert float((pos_after - expected_pos).abs().max().item()) == 0.0
    assert torch.equal(pos_before, pos_after)
    assert float(expected_inv[0].item()) == pytest.approx(1.0)
    assert float(expected_inv[-1].item()) == pytest.approx(1e-4, rel=1e-5)

    # 3. Exact audio_encoder forward parity before vs after reload, preserving dtype/device.
    torch.manual_seed(7)
    mel = torch.randn(1, 128, 32, dtype=target_dtype)
    with torch.inference_mode():
        y_before = orig.audio_encoder(mel).last_hidden_state
        y_after = cap.model.audio_encoder(mel).last_hidden_state
    assert y_after.device == torch.device("cpu")
    assert y_after.dtype == target_dtype
    assert torch.isfinite(y_after).all()
    assert float(y_after.abs().max().item()) > 0.0
    assert float((y_before - y_after).abs().max().item()) == 0.0

    # 4. End-to-end processor + caption() smoke on synthetic 16 kHz audio.
    assert cap.proc.config.mel_dtype == target_dtype
    t = np.arange(8000, dtype=np.float32) / 16000.0
    wav = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    row = cap.caption(wav)
    assert isinstance(row["caption"], str)
    assert 0 <= row["new_tokens"] <= 2
    assert row["loader"] == MOSS_LOADER_VERSION
