"""
Verify that the project `.venv` is healthy, CI-aligned, and CUDA-ready for Phase 5.

Run from repository root:
    .venv/Scripts/python.exe scripts/check_venv.py
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

CORE_PACKAGES = (
    "cardio_env",
    "numpy",
    "scipy",
    "trimesh",
    "rtree",
    "networkx",
    "pyvista",
    "gymnasium",
    "matplotlib",
    "pytest",
    "ruff",
)

RL_PACKAGES = ("torch", "torch_geometric")


def check_imports(names: tuple[str, ...]) -> list[str]:
    """Import each package and return human-readable failures, if any."""
    failures: list[str] = []
    for name in names:
        try:
            mod = importlib.import_module(name)
            ver = getattr(mod, "__version__", "installed")
            print(f"[OK]   {name:18s} {ver}")
        except Exception as exc:
            failures.append(f"{name}: {exc}")
            print(f"[FAIL] {name:18s} {exc}")
    return failures


def check_cuda() -> list[str]:
    """Verify PyTorch CUDA availability and execute a minimal kernel on device 0."""
    import torch

    if not torch.cuda.is_available():
        msg = f"CUDA unavailable in torch {torch.__version__} (torch.version.cuda={torch.version.cuda})"
        print(f"[FAIL] cuda               {msg}")
        return [msg]

    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    vram_mib = props.total_memory / (1024**2)
    a = torch.randn((256, 256), device="cuda", dtype=torch.float32)
    c = (a @ a).sum().item()
    torch.cuda.synchronize()
    print(
        f"[OK]   cuda               torch={torch.__version__} (cu={torch.version.cuda}) | "
        f"{props.name} ({vram_mib:.0f} MiB) | smoke_sum={c:.2f}"
    )
    return []


def main() -> int:
    parser = argparse.ArgumentParser(description="Check Cardio-Env 2.0 venv & CUDA health.")
    parser.add_argument("--no-cuda", action="store_true", help="Skip PyTorch/PyG/CUDA checks.")
    args = parser.parse_args()

    in_venv = sys.prefix != sys.base_prefix
    exe = Path(sys.executable)
    print(f"[INFO] Python             {sys.version.split()[0]} ({exe})")
    print(f"[INFO] Active venv        {in_venv} (prefix={sys.prefix})")

    failures: list[str] = []
    if not in_venv:
        failures.append(f"Not running inside a virtual environment ({exe})")

    failures.extend(check_imports(CORE_PACKAGES))
    if not args.no_cuda:
        rl_failures = check_imports(RL_PACKAGES)
        failures.extend(rl_failures)
        if not rl_failures:
            failures.extend(check_cuda())

    if failures:
        print("\n[FAIL] Environment check failed:")
        for err in failures:
            print(f"  - {err}")
        return 1

    print("\n[PASS] Virtual environment verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
