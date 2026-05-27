from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest

TEAM_ROOT = Path(__file__).resolve().parent.parent
KERNEL_SRC = TEAM_ROOT / "kernel" / "src"
if KERNEL_SRC.is_dir():
    sys.path.insert(0, str(KERNEL_SRC))


# Some cloud images fail when torch auto-loads torch_npu implicitly.
# Import torch_npu explicitly during pytest startup to stabilize collection.
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
try:
    import torch_npu as _torch_npu
except (ImportError, OSError):
    _torch_npu = None

torch_npu = _torch_npu


def pytest_addoption(parser) -> None:
    parser.addoption(
        "--ptfile_path",
        type=str,
        default=None,
        help="task testcase .pt path",
    )


@pytest.fixture(scope="function")
def ptfile_path(request) -> str:
    node_id = request.node.nodeid
    asset_names = [
        "merge_attn_states_test_v2.pt",
        "test_kda_gate_fwd_kernel_v2.pt",
    ]
    if "kda_gate_fwd" in node_id:
        asset_names.reverse()

    workspace_root = Path(__file__).resolve().parents[10]
    asset_roots = (
        Path(__file__).resolve().parent / "assets" / "attention",
        workspace_root / "test_assets" / "attention",
        workspace_root / "test_assets",
    )
    candidate_assets = []
    for asset_name in asset_names:
        for root in asset_roots:
            candidate_assets.append(root / asset_name)
    path = request.config.getoption("--ptfile_path") or os.environ.get(
        "TRITON_ASCEND_PTFILE_PATH"
    )
    if not path:
        for candidate in candidate_assets:
            if candidate.exists():
                path = str(candidate)
                break
    if not path:
        pytest.skip(
            "set --ptfile_path or TRITON_ASCEND_PTFILE_PATH before running task-driven tests"
        )
    if not os.path.exists(path):
        pytest.fail(f"the pt file does not exist: {path}")
    return path
