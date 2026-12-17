"""Additional options for the opt-in real-weight OmniEVIE tests."""

import os
from collections.abc import Generator

import pytest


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
