"""Shared fixtures, and options for the opt-in real-weight OmniEVIE tests."""

import os
import shutil
import sys
from collections.abc import Generator

import pytest

#: Every poppler tool media_index.documents runs.
_POPPLER_TOOLS = ("pdftotext", "pdfinfo", "pdftoppm")


def _hide_poppler(monkeypatch: pytest.MonkeyPatch) -> None:
    real_which = shutil.which

    def which_without_poppler(
        cmd: str, mode: int = os.F_OK | os.X_OK, path: str | None = None
    ) -> str | None:
        return None if cmd in _POPPLER_TOOLS else real_which(cmd, mode, path)

    monkeypatch.setattr(shutil, "which", which_without_poppler)


@pytest.fixture
def no_pdf_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make pypdfium2 unimportable and poppler absent, and re-arm the no-backend warning."""
    import media_index.documents as docs

    monkeypatch.setitem(sys.modules, "pypdfium2", None)
    _hide_poppler(monkeypatch)
    monkeypatch.setattr(docs, "_WARNED_NO_PDF_BACKEND", False)


@pytest.fixture(params=["pypdfium2", "poppler"])
def pdf_backend(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run a test once per PDF backend with the other one hidden; skip a backend not installed."""
    if request.param == "pypdfium2":
        pytest.importorskip("pypdfium2")
        _hide_poppler(monkeypatch)
    else:
        if missing := [t for t in _POPPLER_TOOLS if shutil.which(t) is None]:
            pytest.skip(f"poppler is not installed: {', '.join(missing)} missing")
        monkeypatch.setitem(sys.modules, "pypdfium2", None)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--gdn-kernel",
        choices=("torch", "fla"),
        default="torch",
        help="Qwen3.5 Gated DeltaNet implementation for the OmniEVIE live GPU tests",
    )


def pytest_configure(config: pytest.Config) -> None:
    if config.getoption("--gdn-kernel") != "fla":
        return
    if os.environ.get("MEDIA_INDEX_GPU_TESTS") != "1":
        raise pytest.UsageError("--gdn-kernel fla requires MEDIA_INDEX_GPU_TESTS=1")
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise pytest.UsageError("--gdn-kernel fla requires PyTorch with CUDA") from exc
    if not torch.cuda.is_available():
        raise pytest.UsageError("--gdn-kernel fla requires a CUDA device")


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_makereport(
    item: pytest.Item,
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    report = yield
    if (
        item.config.getoption("--gdn-kernel") == "fla"
        and item.path.name == "test_omnievie_gpu.py"
        and report.skipped
        and not hasattr(report, "wasxfail")
    ):
        report.outcome = "failed"
        report.longrepr = f"--gdn-kernel fla requires this check to run. {report.longrepr}"
    return report
