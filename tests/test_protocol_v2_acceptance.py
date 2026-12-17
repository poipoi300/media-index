"""Run the protocol v2 acceptance harness (`evals/protocol_v2_acceptance.py`, issue #18).

The default run is scaled down: 500 files and a 512 KiB daemon JSON cap stand in for 50k files
and the 256 MiB ceiling, through the same daemon process, framing and checks. Set
``MEDIA_INDEX_RUN_ACCEPTANCE=1`` to run the full 50k-item proof as well.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS_PATH = REPO_ROOT / "evals" / "protocol_v2_acceptance.py"


def _load_harness() -> ModuleType:
    spec = importlib.util.spec_from_file_location("protocol_v2_acceptance", HARNESS_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


harness = _load_harness()


def _v1_ref_available(ref: str) -> bool:
    probe = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
        capture_output=True,
        check=False,
    )
    return probe.returncode == 0


def _config(workdir: Path, **overrides: object) -> object:
    base: dict[str, object] = {
        "workdir": workdir,
        "items": 500,
        "visual_dim": 512,
        "audio_dim": 384,
        "replace_fraction": 0.02,
        "max_rss_mib": 4096.0,
        "max_response_bytes": 512 * 1024,
        "v1_ref": harness.DEFAULT_V1_REF,
        "timeout_s": 300.0,
    }
    base.update(overrides)
    return harness.Config(**base)


def test_scaled_acceptance_streams_replaces_and_falls_back(tmp_path: Path) -> None:
    has_v1_ref = _v1_ref_available(harness.DEFAULT_V1_REF)
    report = harness.run_acceptance(
        _config(tmp_path, v1_ref=harness.DEFAULT_V1_REF if has_v1_ref else None)
    )

    binary = report["embed_binary"]
    assert binary["items"] == 500
    assert binary["items_by_modality"] == dict.fromkeys(sorted(harness.FILE_MODALITIES), 100)
    assert binary["vectors_verified_bit_exact"] == 500
    assert binary["crosses_daemon_json_cap"] is True
    assert binary["total_binary_bytes"] == 400 * 512 * 4 + 100 * 384 * 4
    assert [s["modality"] for s in binary["streams"]] == list(harness.FILE_MODALITIES)
    assert report["embed_inline_json"]["error_code"] == "response_too_large"

    replacement = report["replacement"]
    assert replacement["replaced"] == 10
    assert replacement["statuses"] == {"ok": 10, "unchanged": 490}
    assert replacement["replaced_by_modality"] == dict.fromkeys(harness.FILE_MODALITIES, 2)
    assert replacement["replaced_by"] == {"rename": 5, "in_place_same_size_same_mtime": 5}
    assert binary["files_encoded"] == 500
    assert replacement["files_encoded"] == 10

    assert report["v1_on_v2_daemon"]["protocol_versions"] == [1]
    if has_v1_ref:
        assert report["v1_daemon_fallback"]["hello_error_code"] == "unknown_command"
    else:
        assert report["v1_daemon_fallback"] == {"skipped": "--v1-ref none"}
    assert report["passed"] is True


def test_acceptance_fails_when_payload_fits_under_the_json_cap(tmp_path: Path) -> None:
    # The proof only counts if the binary payload is too big for a JSON line.
    with pytest.raises(harness.AcceptanceError, match="does not cross"):
        harness.run_acceptance(
            _config(tmp_path, items=50, max_response_bytes=64 * 1024 * 1024, v1_ref=None)
        )


@pytest.mark.skipif(
    os.environ.get("MEDIA_INDEX_RUN_ACCEPTANCE") != "1",
    reason="set MEDIA_INDEX_RUN_ACCEPTANCE=1 for the full 50k-item, >256 MiB proof",
)
def test_full_50k_acceptance(tmp_path: Path) -> None:
    has_v1_ref = _v1_ref_available(harness.DEFAULT_V1_REF)
    report = harness.run_acceptance(
        _config(
            tmp_path,
            items=50_000,
            visual_dim=1536,
            audio_dim=1152,
            replace_fraction=0.01,
            max_response_bytes=harness.OLD_JSON_CEILING_BYTES,
            v1_ref=harness.DEFAULT_V1_REF if has_v1_ref else None,
            timeout_s=1800.0,
        )
    )
    assert report["embed_binary"]["crosses_old_256_mib_json_ceiling"] is True
    assert report["replacement"]["statuses"] == {"ok": 500, "unchanged": 49_500}
    assert report["passed"] is True
